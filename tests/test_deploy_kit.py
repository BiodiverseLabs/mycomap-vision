"""The Lightsail kit's files agree with each other and with the app's limits."""

import json
import re

from test_nightly import box  # noqa: F401  (a server box with a release, for the preload wait)

from mycomap_vision import aws, config, guards

KIT = config.REPO_ROOT / "deploy" / "lightsail"


def read(name: str) -> str:
    return (KIT / name).read_text(encoding="utf-8")


def env_template() -> dict[str, str]:
    out = {}
    for line in read("vision.env.template").splitlines():
        if line.strip() and not line.startswith("#"):
            k, _, v = line.partition("=")
            out[k.strip()] = v.strip()
    return out


def test_nginx_the_service_and_deploy_agree_on_the_app_port():
    service_port = re.search(r"mv serve --host 127\.0\.0\.1 --port (\d+)",
                             read("mycomap-vision.service")).group(1)
    assert "proxy_pass http://127.0.0.1:<PORT>;" in read("nginx-vision.conf.template")
    assert f'PORT="${{PORT:-{service_port}}}"' in read("deploy.sh")


def locations(conf: str) -> dict[str, str]:
    """The TLS server's location blocks: {'/': body, '^~ /review/': body, ...}."""
    tls = conf[conf.index("listen 443"):]
    return {m.group(1).strip(): m.group(2)
            for m in re.finditer(r"location ([^{]+)\{(.*?)\n    \}", tls, re.S)}


def directives(body: str) -> list[str]:
    return [ln.strip() for ln in body.splitlines() if ln.strip() and not ln.strip().startswith("#")]


def test_every_request_passes_the_sign_in_gate_in_the_app():
    conf = read("nginx-vision.conf.template")
    # nginx must not serve the built site itself, or pages would skip the gate.
    assert "try_files" not in conf and "root /var/www/mycomap-vision" not in conf
    assert "alias " not in conf
    # Every location of the site proxies to the one app, and nothing else proxies: the
    # site (/) and the E17 review page's two prefixes, which differ only in logging and
    # headers (below).
    locs = locations(conf)
    assert set(locs) == {"/", "^~ /review/", "^~ /api/e17/"}
    assert conf.count("proxy_pass ") == len(locs)
    for name, body in locs.items():
        assert directives(body).count("proxy_pass http://127.0.0.1:<PORT>;") == 1, name


def test_the_review_page_locations_log_nothing_and_send_no_referrer():
    conf = read("nginx-vision.conf.template")
    locs = locations(conf)
    site = [x for x in directives(locs["/"]) if x.startswith("proxy_")]
    for name in ("^~ /review/", "^~ /api/e17/"):
        d = directives(locs[name])
        assert "access_log off;" in d
        # Its own add_header drops the server's, so it includes the snippet again.
        assert "include /etc/nginx/snippets/mycomap-vision-headers.conf;" in d
        assert 'add_header Referrer-Policy "no-referrer" always;' in d
        # The same proxying as the site's location, nothing more and nothing less.
        assert [x for x in d if x.startswith("proxy_")] == site, name
    assert "access_log off;" not in directives(locs["/"])
    # The snippet no longer sets a Referrer-Policy; the server sets the site's.
    snippet = read("nginx-vision-headers.conf").splitlines()
    assert not [ln for ln in snippet if ln.startswith("add_header") and "Referrer-Policy" in ln]
    tls = conf[conf.index("listen 443"):]
    server = tls[:tls.index("location /")]
    assert 'add_header Referrer-Policy "strict-origin-when-cross-origin" always;' in server


def test_the_review_token_never_reaches_nginx_logs():
    conf = read("nginx-vision.conf.template")
    locs = locations(conf)
    for name in ("^~ /review/", "^~ /api/e17/"):
        # An upstream error (a restart while autosave retries) logs the request line.
        assert "error_log /var/log/nginx/error.log crit;" in directives(locs[name]), name
    tls = conf[conf.index("listen 443"):]
    server = tls[:tls.index("location /")]
    assert "access_log /var/log/nginx/access.log mv_timed if=$mv_log_request;" in server
    # The map nginx evaluates, tried here with Python's re (same syntax for these patterns):
    # 0 = not logged. The sign-in redirect carries the token in returnTo.
    block = re.search(r"map \$request_uri \$mv_log_request \{(.*?)\n\}", conf, re.S).group(1)
    rules = [(m.group(1), m.group(2)) for m in re.finditer(r"~\*(\S+)\s+(\d);", block)]
    assert rules and "default                 1;" in block

    def logged(uri: str) -> bool:
        return not any(re.search(rx, uri, re.I) for rx, v in rules if v == "0")
    token = "A" * 40
    for uri in (f"/review/{token}", f"/api/e17/{token}/items", f"//review/{token}",
                f"/auth/signin?returnTo=%2Freview%2F{token}",
                f"/auth/signin?returnTo=%2fapi%2fe17%2f{token}%2fitems"):
        assert not logged(uri), uri
    for uri in ("/", "/research/benchmarks", "/api/identify", "/r/abc123",
                "/auth/signin?returnTo=%2Fabout"):
        assert logged(uri), uri


def test_scripts_styles_and_answers_are_sent_compressed_but_never_photos_or_the_review_page():
    locs = locations(read("nginx-vision.conf.template"))
    site = directives(locs["/"])
    assert "gzip on;" in site
    [types] = [x for x in site if x.startswith("gzip_types ")]
    # What the app calls its files: Python's own table differs by machine, so both names.
    assert {"text/javascript", "application/javascript", "text/css", "application/json"} <= set(
        types.rstrip(";").split()[1:])
    assert "image/jpeg" not in types and "*" not in types
    for name in ("^~ /review/", "^~ /api/e17/"):
        assert not [x for x in directives(locs[name]) if x.startswith("gzip")], name


def test_the_log_says_how_long_photos_took_to_send_and_still_starts_like_any_nginx_log():
    conf = read("nginx-vision.conf.template")
    fmt = re.search(r"log_format mv_timed (.*?);", conf, re.S).group(1)
    line = "".join(re.findall(r"'([^']*)'", fmt))
    assert line.startswith('$remote_addr - $remote_user [$time_local] "$request" $status '
                           '$body_bytes_sent "$http_referer" "$http_user_agent"')
    assert "rt=$request_time urt=$upstream_response_time len=$request_length" in line
    assert "proxy_request_buffering on;" in directives(locations(conf)["/"])


def test_nginx_accepts_the_largest_request_the_app_allows():
    mb = int(re.search(r"client_max_body_size (\d+)m;", read("nginx-vision.conf.template")).group(1))
    assert mb * 2**20 >= guards.MAX_REQUEST_BYTES


def test_the_app_sees_the_visitor_address_not_a_forged_header():
    conf = read("nginx-vision.conf.template")
    assert "proxy_set_header X-Forwarded-For $remote_addr;" in conf
    assert "$proxy_add_x_forwarded_for" not in conf       # appending would pass a forged value
    assert "include /etc/nginx/snippets/cloudflare-realip.conf;" in conf
    assert "real_ip_header CF-Connecting-IP;" in read("cloudflare-realip.sh")


def test_api_errors_are_never_turned_into_pages():
    assert "proxy_intercept_errors off;" in read("nginx-vision.conf.template")


def test_pages_allow_the_inat_photo_hosts_and_stay_out_of_search_engines():
    headers = read("nginx-vision-headers.conf")
    for host in ("https://inaturalist-open-data.s3.amazonaws.com", "https://static.inaturalist.org"):
        assert host in headers
    assert 'X-Robots-Tag "noindex, nofollow"' in headers


def test_pages_allow_every_host_a_shown_photo_comes_from():
    # Specimen cards show MO photos too (record sources, 2026-10-09): licenses.photo_url
    # gives https://mushroomobserver.org/images/..., which may redirect to a subdomain.
    from mycomap_vision import licenses
    img_src = re.search(r"img-src ([^;]+);", read("nginx-vision-headers.conf")).group(1).split()
    mo = licenses.photo_url("mo", "https://mushroomobserver.org/images/thumb/12.jpg?1", "medium")
    assert mo.startswith("https://mushroomobserver.org/")
    assert "https://mushroomobserver.org" in img_src and "https://*.mushroomobserver.org" in img_src
    inat = licenses.photo_url("inat", "https://inaturalist-open-data.s3.amazonaws.com/photos/1/large.jpg",
                              "medium")
    assert any(inat.startswith(h + "/") for h in img_src), inat


def test_pages_allow_the_map_tiles_and_nothing_else_new():
    # The Identify page's map (web/src/components/LocationPicker.tsx): its tiles are images.
    picker = (config.REPO_ROOT / "web" / "src" / "components" / "LocationPicker.tsx").read_text(
        encoding="utf-8")
    headers = read("nginx-vision-headers.conf")
    img_src = re.search(r"img-src ([^;]+);", headers).group(1).split()
    for url in re.findall(r'url: "(https://[^"]+)"', picker):
        host = re.match(r"https://([^/]+)/", url).group(1).replace("{s}.", "*.")
        assert f"https://{host}" in img_src, host
    # Place search goes through Vision's own /api/geocode, so the page talks to no one else.
    assert "connect-src 'self';" in headers


def test_the_box_starts_with_the_whole_site_behind_mycomap_org_sign_in():
    env = env_template()
    assert env["MV_SIGNIN"] == "all"
    assert env["MV_PUBLIC_ORIGIN"] == "https://vision.mycomap.org"
    assert env["MV_SIGNIN_ISSUER"] == "https://mycomap.org"
    assert env["MV_RELEASE_ROOT"] == "/srv/mycomap-vision"


def test_the_service_may_write_only_where_releases_and_weights_live():
    service = read("mycomap-vision.service")
    env = env_template()
    assert "ProtectSystem=strict" in service
    writable = re.search(r"ReadWritePaths=(.+)", service).group(1).split()
    for key in ("MV_RELEASE_ROOT", "HF_HOME"):
        assert any(env[key] == w or env[key].startswith(w + "/") for w in writable), key


def test_no_secret_address_or_bucket_is_committed_in_the_kit():
    for path in list(KIT.iterdir()) + [config.REPO_ROOT / "docs" / "deploy.md"]:
        text = path.read_text(encoding="utf-8")
        assert not re.search(r"\b\d{1,3}(\.\d{1,3}){3}\b", text.replace("127.0.0.1", "")), path
        assert "PRIVATE KEY" not in text, path
        assert "mycomap-vision-data" not in text, path
    env = env_template()
    assert env["MV_S3_BUCKET"] == "<BUCKET>" and env["MV_AWS_REGION"] == "<REGION>"


def test_the_box_may_only_read_releases_and_keep_site_runs(monkeypatch):
    """Releases read-only; the site's run links (runs.py) put, read and delete under
    site-runs/ only: never runs/ (the downloader's and trainer's), never a listing."""
    monkeypatch.setenv("MV_S3_BUCKET", "bucket-x")
    monkeypatch.setenv("MV_AWS_REGION", "us-east-2")
    policy = json.loads(aws.render_policy("box-policy.template.json"))
    releases, site_runs = policy["Statement"]
    assert all(s["Effect"] == "Allow" for s in policy["Statement"])
    assert releases["Action"] == "s3:GetObject"
    assert releases["Resource"] == "arn:aws:s3:::bucket-x/releases/*"
    assert sorted(site_runs["Action"]) == ["s3:DeleteObject", "s3:GetObject", "s3:PutObject"]
    assert site_runs["Resource"] == "arn:aws:s3:::bucket-x/site-runs/*"


def test_scripts_stop_at_the_first_failure():
    for name in ("provision.sh", "deploy.sh", "cloudflare-realip.sh"):
        assert "set -euo pipefail" in read(name), name


def test_the_web_build_runs_where_its_pnpm_version_is_pinned():
    deploy = read("deploy.sh")
    assert "pnpm --dir" not in deploy
    assert "(cd web && pnpm install --frozen-lockfile" in deploy


def _preload_wait(tmp_path, answers: list[str | None],
                  verify: str = 'echo "VERIFY RAN"') -> "subprocess.CompletedProcess[str]":
    """Run deploy.sh's own preload wait (up to verify.sh), in bash, as the box would: under
    `set -euo pipefail`, with `curl` answering each /api/health call from `answers` in turn
    (None: the call times out, as while the model loads) and `sleep` adding 100 s at once.
    verify.sh is replaced by `verify` (a marker line by default)."""
    import subprocess

    import pytest
    bash = _git_bash()
    if not bash:
        pytest.skip("needs bash")
    script = read("deploy.sh").replace("\r\n", "\n")
    wait = script[script.index("preload_state() {"):script.index("bash deploy/lightsail/verify.sh")]
    tmp_path.mkdir(parents=True, exist_ok=True)
    for i, a in enumerate(answers):
        (tmp_path / f"answer{i}").write_text("" if a is None else a, encoding="utf-8")
        if a is None:
            (tmp_path / f"answer{i}.timeout").write_text("", encoding="utf-8")
    d = str(tmp_path).replace("\\", "/")
    fake = f"""set -euo pipefail
PORT=8010
curl() {{
  n=$(cat "{d}/calls" 2>/dev/null || echo 0); echo $((n + 1)) > "{d}/calls"
  [ -f "{d}/answer$n" ] || n={len(answers) - 1}   # the last answer repeats
  if [ -f "{d}/answer$n.timeout" ]; then echo "curl: (28) timed out" >&2; return 28; fi
  cat "{d}/answer$n"
}}
sleep() {{ SECONDS=$((SECONDS + 100)); }}
"""
    return subprocess.run([bash, "-c", fake + wait + verify + "\n"],
                          capture_output=True, text=True, timeout=60)


def _preload_state_seen_by_deploy(health_body: str, tmp_path) -> str:
    """deploy.sh's own reading of the preload state in `health_body`."""
    out = _preload_wait(tmp_path, [health_body])
    assert out.returncode == 0, out.stdout + out.stderr
    first = out.stdout.splitlines()[1]
    return ("ready" if "ready after" in first else "failed" if "preload failed" in first
            else "off" if "no preload" in first else first)


def test_deploy_waits_for_the_model_and_not_for_the_nightly_updates_state(box, tmp_path):
    import time

    from fastapi.testclient import TestClient
    from test_api import open_limits
    from test_models_and_scoreboard import Const
    from test_nightly import QUIET, RID

    from mycomap_vision import nightly
    from mycomap_vision.api import create_app
    layer = nightly.prepare(box, **QUIET)
    client = TestClient(create_app(
        layer.manifest, box / "releases" / RID / "embeddings",
        backbone_loader=lambda name: Const(name), limits=open_limits(), background=False,
        layer=layer, note=lambda s: None, preload=["m1/nearest"],
        nightly_settings=nightly.Settings()))
    for _ in range(200):
        body = client.get("/api/health").text
        if '"preload":{"state":"loading"' not in body:
            break
        time.sleep(0.05)
    assert '"nightly":' in body and body.count('"state":') == 2     # both blocks have a state
    assert _preload_state_seen_by_deploy(body, tmp_path / "a") == "ready"
    assert _preload_state_seen_by_deploy('{"ok":true,"preload":{"state":"failed","error":"x"},'
                                         '"nightly":{"state":"ok"}}', tmp_path / "b") == "failed"


LOADING = '{"ok":true,"preload":{"state":"loading"},"nightly":{"state":"ok"}}'
READY = '{"ok":true,"preload":{"state":"ready"},"nightly":{"state":"ok"}}'


def test_a_slow_health_call_while_the_model_loads_does_not_end_the_deploy(tmp_path):
    # 2026-10-11: one health call timed out during the 70 s preload and set -e ended the
    # deploy before verify.sh ran.
    out = _preload_wait(tmp_path, [LOADING, None, None, READY])
    assert out.returncode == 0, out.stdout + out.stderr
    assert "ready after" in out.stdout
    assert out.stdout.rstrip().endswith("VERIFY RAN")


def test_health_without_a_preload_block_keeps_waiting_instead_of_failing(tmp_path):
    out = _preload_wait(tmp_path, ['{"ok":true}', READY])
    assert out.returncode == 0, out.stdout + out.stderr
    assert out.stdout.rstrip().endswith("VERIFY RAN")


def test_a_model_still_loading_after_five_minutes_is_reported_and_verify_still_runs(tmp_path):
    out = _preload_wait(tmp_path, [LOADING])
    assert out.returncode == 0, out.stdout + out.stderr
    assert "still loading after 300 s" in out.stdout
    assert out.stdout.rstrip().endswith("VERIFY RAN")


def test_verify_runs_last_so_a_failed_check_still_fails_the_deploy(tmp_path):
    script = read("deploy.sh").replace("\r\n", "\n")
    # verify.sh, then only the final check (2026-10-27) after it
    assert "bash deploy/lightsail/verify.sh" in script.split('echo "==> final check"')[0]
    out = _preload_wait(tmp_path, [LOADING, None, READY], verify='echo "VERIFY RAN"; exit 1')
    assert "VERIFY RAN" in out.stdout
    assert out.returncode != 0


def test_a_failed_preload_whose_health_then_times_out_still_reaches_verify(tmp_path):
    out = _preload_wait(tmp_path, ['{"ok":true,"preload":{"state":"failed","error":"x"}}', None])
    assert out.returncode == 0, out.stdout + out.stderr
    assert "preload failed" in out.stdout
    assert out.stdout.rstrip().endswith("VERIFY RAN")


def _git_bash():
    import os
    import shutil
    if os.name == "nt":
        path = r"C:\Program Files\Git\bin\bash.exe"     # not WSL's bash.exe
        return path if os.path.exists(path) else None
    return shutil.which("bash")


def test_a_deploy_pulls_the_private_research_checkout_and_never_fails_on_it(tmp_path):
    """Experiments and the paper draft live in a private repo cloned next to the app
    (config.RESEARCH_DIR); the deploy brings it up to date, and only warns without it."""
    import os
    import subprocess

    import pytest
    bash = _git_bash()
    if not bash:
        pytest.skip("needs bash and git")

    def git(cwd, *args):
        subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", "-c",
                        "core.autocrlf=false", *args], cwd=cwd, check=True,
                       capture_output=True)

    def repo(name, files):
        origin = tmp_path / f"{name}-origin"
        for rel, text in files.items():
            (origin / rel).parent.mkdir(parents=True, exist_ok=True)
            (origin / rel).write_bytes(text.encode())
        git(origin, "init", "-q", "-b", "main")
        git(origin, "add", "-A")
        git(origin, "commit", "-q", "-m", "first")
        return origin

    code = repo("app", {"deploy/lightsail/deploy.sh": read("deploy.sh").replace("\r\n", "\n")})
    app = tmp_path / "app"
    git(tmp_path, "clone", "-q", str(code), str(app))
    env_file = tmp_path / "vision.env"
    env_file.write_text("MV_S3_BUCKET=b\n")
    env = {**os.environ, "APP_DIR": str(app).replace("\\", "/"),
           "ENV_FILE": str(env_file).replace("\\", "/"), "DEPLOY_STOP_AFTER_PULL": "1",
           "HOME": str(tmp_path).replace("\\", "/")}

    def deploy():
        out = subprocess.run([bash, str(app / "deploy" / "lightsail" / "deploy.sh")],
                             env=env, capture_output=True, text=True, timeout=60)
        assert out.returncode == 0, out.stdout + out.stderr
        return out.stdout

    assert "Experiments and Paper will be empty" in deploy()       # no checkout: warn only
    research = repo("research", {"experiments/2026-10-01-a.md": "a"})
    git(tmp_path, "clone", "-q", str(research), str(tmp_path / "app-research"))
    (research / "experiments" / "2026-10-12-b.md").write_bytes(b"b")
    git(research, "add", "-A")
    git(research, "commit", "-q", "-m", "new entry")
    assert "research pages: git pull" in deploy()
    assert (tmp_path / "app-research" / "experiments" / "2026-10-12-b.md").read_text() == "b"


def test_a_pull_that_changes_deploy_sh_runs_the_new_script(tmp_path):
    import subprocess

    import pytest
    bash = _git_bash()
    if not bash:
        pytest.skip("needs bash and git")

    def git(cwd, *args):
        subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", "-c",
                        "core.autocrlf=false", *args], cwd=cwd, check=True,
                       capture_output=True)

    script = read("deploy.sh").replace("\r\n", "\n")
    origin = tmp_path / "origin"
    (origin / "deploy" / "lightsail").mkdir(parents=True)
    target = origin / "deploy" / "lightsail" / "deploy.sh"
    target.write_bytes(script.encode())
    git(origin, "init", "-q", "-b", "main")
    git(origin, "add", "-A")
    git(origin, "commit", "-q", "-m", "old")
    app = tmp_path / "app"
    git(tmp_path, "clone", "-q", str(origin), str(app))
    # The next commit changes the script: its new line must run in this deploy.
    marker = 'echo "    now at $(git log --oneline -1)"\n'
    assert marker in script
    target.write_bytes(script.replace(marker, marker + 'echo "NEW SCRIPT RAN"\n').encode())
    git(origin, "commit", "-q", "-am", "new")
    env_file = tmp_path / "vision.env"
    env_file.write_text("MV_S3_BUCKET=b\n")
    import os
    env = {**os.environ, "APP_DIR": str(app).replace("\\", "/"),
           "ENV_FILE": str(env_file).replace("\\", "/"), "DEPLOY_STOP_AFTER_PULL": "1",
           "HOME": str(tmp_path).replace("\\", "/")}
    out = subprocess.run([bash, str(app / "deploy" / "lightsail" / "deploy.sh")], env=env,
                         capture_output=True, text=True, timeout=60)
    assert out.returncode == 0, out.stdout + out.stderr
    assert "running the new one" in out.stdout
    assert out.stdout.count("NEW SCRIPT RAN") == 1


# --- the deploy counts only the process it started (2026-10-27: "All checks passed" over 502s) -----

def _restart_to_end(tmp_path, local: list[str | None], nginx: str, states: list[str],
                    verify: str = 'echo "VERIFY RAN"'):
    """Run deploy.sh from the restart to its end, in bash, under `set -euo pipefail`: `date` is
    1000 at the restart, each local /api/health call answers from `local` in turn (None: no
    server), the call through nginx (curl --resolve) answers `nginx` ("<body>\\n<code>"), and
    `systemctl show` answers from `states` in turn. verify.sh is replaced by `verify`."""
    import subprocess

    import pytest
    bash = _git_bash()
    if not bash:
        pytest.skip("needs bash")
    script = read("deploy.sh").replace("\r\n", "\n")
    tail = script[script.index('echo "==> restarting the server"'):]
    tail = tail.replace("bash deploy/lightsail/verify.sh", verify)
    tmp_path.mkdir(parents=True, exist_ok=True)
    d = str(tmp_path).replace("\\", "/")
    for i, a in enumerate(local):
        (tmp_path / f"local{i}").write_text("" if a is None else a, encoding="utf-8")
        if a is None:
            (tmp_path / f"local{i}.down").write_text("", encoding="utf-8")
    for i, s in enumerate(states):
        (tmp_path / f"state{i}").write_text(s, encoding="utf-8")
    (tmp_path / "nginx").write_text(nginx, encoding="utf-8")
    fake = f"""set -euo pipefail
PORT=8010
HOST=vision.mycomap.org
date() {{ echo 1000; }}
sudo() {{ "$@"; }}
journalctl() {{ echo "(journal)"; }}
systemctl() {{
  [ "$1" = show ] || return 0
  n=$(cat "{d}/scalls" 2>/dev/null || echo 0); echo $((n + 1)) > "{d}/scalls"
  [ -f "{d}/state$n" ] || n={len(states) - 1}
  cat "{d}/state$n"
}}
curl() {{
  case " $* " in *" --resolve "*) cat "{d}/nginx"; return 0 ;; esac
  n=$(cat "{d}/calls" 2>/dev/null || echo 0); echo $((n + 1)) > "{d}/calls"
  [ -f "{d}/local$n" ] || n={len(local) - 1}
  if [ -f "{d}/local$n.down" ]; then echo "curl: (7) Failed to connect" >&2; return 7; fi
  cat "{d}/local$n"
}}
sleep() {{ SECONDS=$((SECONDS + 100)); }}
"""
    return subprocess.run([bash, "-c", fake + tail], capture_output=True, text=True, timeout=120)


NEW = '{"ok":true,"started":1003,"preload":{"state":"ready"},"nightly":{"state":"ok"}}'
OLD = '{"ok":true,"started":900,"preload":{"state":"ready"},"nightly":{"state":"ok"}}'
UP = "NRestarts=0\nExecMainStartTimestamp=Tue 2026-10-27 09:19:59 UTC\n"


def test_a_deploy_passes_only_on_the_process_it_started_answering_through_nginx(tmp_path):
    out = _restart_to_end(tmp_path, [None, OLD, NEW], NEW + "\n200", [UP])
    assert out.returncode == 0, out.stdout + out.stderr
    assert "up after 3 s" in out.stdout                     # not at the old process's answer
    assert "VERIFY RAN" in out.stdout
    assert out.stdout.rstrip().endswith("no restarts")     # the final check is the last word


def test_an_answer_from_any_other_process_on_the_port_never_passes(tmp_path):
    out = _restart_to_end(tmp_path / "old", [OLD], OLD + "\n200", [UP])
    assert out.returncode != 0 and "did not answer in 60 s" in out.stdout
    assert "VERIFY RAN" not in out.stdout
    nodate = '{"ok":true,"preload":{"state":"ready"}}'      # a server too old to say when it started
    out = _restart_to_end(tmp_path / "nodate", [nodate], nodate + "\n200", [UP])
    assert out.returncode != 0 and "did not answer in 60 s" in out.stdout
    out = _restart_to_end(tmp_path / "down", [None], "\n000", [UP])     # nothing listening (the incident)
    assert out.returncode != 0 and "did not answer in 60 s" in out.stdout


def test_a_restart_during_the_deploy_fails_it_after_verify(tmp_path):
    again = "NRestarts=1\nExecMainStartTimestamp=Tue 2026-10-27 09:25:21 UTC\n"
    out = _restart_to_end(tmp_path, [NEW], NEW + "\n200", [UP, again])
    assert out.returncode != 0 and "restarted during the deploy" in out.stdout
    assert "VERIFY RAN" in out.stdout


def test_the_site_through_nginx_must_answer_from_this_process(tmp_path):
    for name, nginx in (("502", "<html>502 Bad Gateway</html>\n502"),
                        ("cached", OLD + "\n200"),                    # an old answer kept by a cache
                        ("not-ok", '{"ok":false,"started":1003}\n200')):
        out = _restart_to_end(tmp_path / name, [NEW], nginx, [UP])
        assert out.returncode != 0, name
        assert "through nginx" in out.stdout, name


def test_a_failed_verify_still_fails_the_deploy_before_the_final_check(tmp_path):
    out = _restart_to_end(tmp_path, [NEW], NEW + "\n200", [UP], verify='echo "VERIFY RAN"; exit 1')
    assert out.returncode != 0 and "VERIFY RAN" in out.stdout
    assert "final check" not in out.stdout


def test_health_says_when_this_process_started(conn, tmp_path):
    import time

    from test_feedback_api import make_site
    before = int(time.time())
    c, _, _ = make_site(conn, tmp_path)
    started = c.get("/api/health").json()["started"]
    assert before <= started <= int(time.time())


def test_a_provisioned_box_has_sam_for_color_the_parts():
    """Color the parts runs SAM in the API process: the box needs the `parts` extra's
    transformers pin and SAM's weights already in HF_HOME (it runs HF_HUB_OFFLINE=1)."""
    import tomllib

    from mycomap_vision import color_parts_sam
    provision = read("provision.sh")
    libs = re.search(r'MODEL_LIBS="\$\{MODEL_LIBS:-([^}]*)\}"', provision).group(1).split()
    prefetch = re.search(r'PREFETCH="\$\{PREFETCH:-([^}]*)\}"', provision).group(1).split()
    extras = tomllib.loads((config.REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    for pin in extras["project"]["optional-dependencies"]["parts"]:
        assert pin in libs, pin
    assert color_parts_sam.SAM_MODEL in prefetch
    assert env_template()["HF_HUB_OFFLINE"] == "1"


def test_the_model_libraries_never_replace_a_version_the_boxs_lock_pins():
    """provision.sh installs them after requirements/box.txt: until December 2026 they put
    Pillow back from 13.0.0 to 12.3.0, the version with the critical decoder advisories."""
    lock = (config.REPO_ROOT / "requirements" / "box.txt").read_text(encoding="utf-8")

    def norm(name: str) -> str:
        return re.sub(r"[-_.]+", "-", name).lower()

    locked = {norm(n): v for n, v in re.findall(r"^([\w.-]+)==([^\s\\;]+)", lock, re.M)}
    provision = read("provision.sh")
    after = {}
    for var in ("TORCH", "MODEL_LIBS"):
        libs = re.search(rf'^{var}="\$\{{{var}:-([^}}]*)\}}"', provision, re.M).group(1)
        after |= {norm(n): v for n, _, v in (lib.partition("==") for lib in libs.split())}
    assert after["pillow"] == locked["pillow"]
    both = after.keys() & locked.keys()
    assert {n: after[n] for n in both} == {n: locked[n] for n in both}


def test_the_trainer_and_the_box_resize_photos_with_the_same_pillow():
    """The trainer makes the reference vectors, the box the query's: Pillow 13 resizes tall
    photos with other rounding than 12.3.0, so the two locks move together."""
    def pillow(name: str) -> str:
        text = (config.REPO_ROOT / "requirements" / name).read_text(encoding="utf-8")
        return re.search(r"^pillow==([^\s\\;]+)", text, re.M).group(1)
    assert pillow("trainer.txt") == pillow("box.txt")
