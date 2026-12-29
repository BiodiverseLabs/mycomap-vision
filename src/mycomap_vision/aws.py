"""Run the photo download on a small EC2 instance that writes straight to S3.

The instance fetches the code and the manifest from the bucket, downloads photos
into the bucket, copies the manifest back every 10 minutes, uploads its log, and
shuts itself down (which terminates it). A backstop shutdown is scheduled at boot
so a stuck run cannot keep billing.

Settings (see .env.example and deploy/aws/README.md): MV_S3_BUCKET, MV_AWS_REGION,
MV_AWS_PROFILE and MV_INSTANCE_ROLE.
"""

from __future__ import annotations

import hashlib
import io
import json
import math
import re
import sqlite3
import subprocess
import tarfile
from datetime import datetime, timezone
from pathlib import Path

from . import config
from .manifest import shippable_snapshot, snapshot

PROJECT_TAG = {"Key": "Project", "Value": "mycomap-vision"}


def bucket() -> str:
    return config.required("MV_S3_BUCKET", "the private S3 bucket for photos and manifests")


def region() -> str:
    return config.required("MV_AWS_REGION", "the AWS region of the bucket and instances")


def instance_role() -> str:
    return config.setting("MV_INSTANCE_ROLE", "mycomap-vision-instance")
MANIFEST_KEY = "manifest/manifest.sqlite"
AMI_PARAMETER = "/aws/service/ami-amazon-linux-latest/al2023-ami-kernel-default-x86_64"

USER_DATA = """#!/bin/bash
set -uo pipefail
BUCKET={bucket}
RUN=runs/{run_id}
LOG=/var/log/mv-download.log
exec > >(tee -a "$LOG") 2>&1
export AWS_DEFAULT_REGION={region}
# Backstop: power off after {backstop_minutes} minutes whatever happens.
shutdown -h +{backstop_minutes}
finish() {{
  aws s3 cp "$LOG" "s3://$BUCKET/$RUN/download.log" || true
  shutdown -h now
}}
trap finish EXIT
( while sleep 900; do aws s3 cp "$LOG" "s3://$BUCKET/$RUN/download.log" >/dev/null 2>&1; done ) &
dnf install -y -q python3.11 python3.11-pip
mkdir -p /opt/mv/data && cd /opt/mv
aws s3 cp "s3://$BUCKET/$RUN/code.tar.gz" code.tar.gz
tar xzf code.tar.gz
python3.11 -m venv .venv
# Pinned, hash-checked packages; the project itself runs from src/, not installed.
.venv/bin/pip install -q --require-hashes -r requirements/downloader.txt || exit 1
aws s3 cp "s3://$BUCKET/{manifest_key}" data/manifest.sqlite
MV_DATA_DIR=/opt/mv/data PYTHONPATH=/opt/mv/src PYTHONUNBUFFERED=1 \\
  .venv/bin/python -m mycomap_vision.cli download-photos \\
  --size {size} --dest "s3://$BUCKET" --checkpoint-to "s3://$BUCKET/{manifest_key}" \\
  --max-hours {max_hours} --static-day-gb {static_day_gb}
"""


def render_user_data(run_id: str, size: str, max_hours: float, bucket_name: str,
                     static_day_gb: float = 20) -> str:
    # The backstop leaves an hour for setup and the final manifest copy.
    backstop = int(max_hours * 60) + 60
    return USER_DATA.format(bucket=bucket_name, run_id=run_id, size=size, max_hours=max_hours,
                            static_day_gb=static_day_gb,
                            region=config.setting("MV_AWS_REGION", "us-east-2"),
                            backstop_minutes=backstop, manifest_key=MANIFEST_KEY)


def session():
    """This machine's AWS session: the MV_AWS_PROFILE profile when set (a laptop), else
    the default chain (on the instance, its role)."""
    import boto3
    return boto3.Session(profile_name=config.setting("MV_AWS_PROFILE"),
                         region_name=config.setting("MV_AWS_REGION"))


def s3_client():
    """One S3 client, shared across download threads, with adaptive retries."""
    from botocore.config import Config
    return session().client("s3", config=Config(retries={"mode": "adaptive",
                                                         "total_max_attempts": 6},
                                                max_pool_connections=32))


def ensure_bucket(s3, bucket: str) -> bool:
    """Create the bucket private and encrypted if it does not exist. Returns True if created."""
    try:
        s3.head_bucket(Bucket=bucket)
        return False
    except s3.exceptions.ClientError as e:
        if e.response.get("Error", {}).get("Code") not in ("404", "NoSuchBucket"):
            raise
    s3.create_bucket(Bucket=bucket,
                     CreateBucketConfiguration={"LocationConstraint": region()})
    s3.put_public_access_block(Bucket=bucket, PublicAccessBlockConfiguration={
        "BlockPublicAcls": True, "IgnorePublicAcls": True,
        "BlockPublicPolicy": True, "RestrictPublicBuckets": True})
    s3.put_bucket_encryption(Bucket=bucket, ServerSideEncryptionConfiguration={
        "Rules": [{"ApplyServerSideEncryptionByDefault": {"SSEAlgorithm": "AES256"}}]})
    s3.put_bucket_tagging(Bucket=bucket, Tagging={"TagSet": [PROJECT_TAG]})
    return True


def code_tarball(ref: str = "HEAD") -> bytes:
    """One commit's code (HEAD by default), never the data folder or uncommitted edits."""
    out = subprocess.run(["git", "archive", "--format=tar.gz", ref], cwd=config.REPO_ROOT,
                         capture_output=True, check=True)
    # Sanity check: it must be a readable tar with pyproject.toml at the top.
    with tarfile.open(fileobj=io.BytesIO(out.stdout), mode="r:gz") as t:
        if "pyproject.toml" not in t.getnames():
            raise RuntimeError("git archive produced no pyproject.toml")
    return out.stdout


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(["git", *args], cwd=repo, capture_output=True, text=True,
                          check=True).stdout.strip()


def release_commit(repo: Path | None = None, allow_dirty: bool = False,
                   allow_unpushed: bool = False, log=print) -> str:
    """The full sha of the commit an instance will run (HEAD, shipped as `git archive`).

    Refused, unless allowed: uncommitted changes to tracked files (they are not sent, so
    the run would not be the code in front of you), and a commit no remote branch holds
    (the run's code_version would name a commit nobody else can look up)."""
    repo = repo or config.REPO_ROOT
    sha = _git(repo, "rev-parse", "HEAD")
    if _git(repo, "status", "--porcelain", "--untracked-files=no"):
        msg = (f"uncommitted changes in {repo}: the instance runs commit {sha[:10]} "
               "WITHOUT them. Commit (and push) first")
        if not allow_dirty:
            raise ValueError(msg + ", or pass --allow-dirty.")
        log(f"WARNING: {msg}.")
    if not _git(repo, "branch", "-r", "--contains", sha):
        msg = f"commit {sha[:10]} is on no remote branch (git push it)"
        if not allow_unpushed:
            raise ValueError(msg + ", or pass --allow-unpushed.")
        log(f"WARNING: {msg}; the run will name a commit only this machine has.")
    return sha


def run_instance_args(run_id: str, ami: str, user_data: str,
                      instance_type: str = "t3.small") -> dict:
    tags = [PROJECT_TAG, {"Key": "Name", "Value": f"mv-downloader-{run_id}"}]
    return {
        "ImageId": ami,
        "InstanceType": instance_type,
        "MinCount": 1, "MaxCount": 1,
        "IamInstanceProfile": {"Name": instance_role()},
        "InstanceInitiatedShutdownBehavior": "terminate",
        "UserData": user_data,
        "MetadataOptions": {"HttpTokens": "required"},
        "BlockDeviceMappings": [{"DeviceName": "/dev/xvda",
                                 "Ebs": {"VolumeSize": 16, "VolumeType": "gp3",
                                         "DeleteOnTermination": True}}],
        "TagSpecifications": [{"ResourceType": "instance", "Tags": tags},
                              {"ResourceType": "volume", "Tags": tags}],
    }


def launch_downloader(conn, size: str = "large", max_hours: float = 120,
                      instance_type: str = "t3.small", static_day_gb: float = 20,
                      log=print) -> dict:
    sess = session()
    s3, ec2, ssm = s3_client(), sess.client("ec2"), sess.client("ssm")
    run_id = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    b = bucket()
    if ensure_bucket(s3, b):
        log(f"Created private bucket s3://{b} in {region()}")
    s3.put_object(Bucket=b, Key=f"runs/{run_id}/code.tar.gz", Body=code_tarball())
    snap = shippable_snapshot(conn, config.DATA_DIR / "manifest-upload.sqlite")
    s3.upload_file(str(snap), b, MANIFEST_KEY)
    log(f"Uploaded code and manifest for run {run_id}")
    ami = ssm.get_parameter(Name=AMI_PARAMETER)["Parameter"]["Value"]
    resp = ec2.run_instances(**run_instance_args(
        run_id, ami, render_user_data(run_id, size, max_hours, b, static_day_gb), instance_type))
    instance_id = resp["Instances"][0]["InstanceId"]
    return {"run_id": run_id, "instance_id": instance_id, "region": region(),
            "log": f"s3://{b}/runs/{run_id}/download.log",
            "manifest": f"s3://{b}/{MANIFEST_KEY}"}


def merge_manifest(conn, remote_path: Path) -> dict:
    """Bring an instance's results into this manifest without replacing it: its S3
    copies are added, and photos it found gone from iNat are marked missing. Anything
    done here meanwhile (local copies, embeddings, scoreboard) is left as it is."""
    conn.execute("attach database ? as remote", (str(remote_path),))
    try:
        with conn:
            before = conn.execute("select count(*) from photo_copies").fetchone()[0]
            conn.execute(
                "insert or ignore into photo_copies select * from remote.photo_copies "
                "where store like 's3://%'")
            added = conn.execute("select count(*) from photo_copies").fetchone()[0] - before
            missing = conn.execute(
                "update photos set status = 'missing', error = (select r.error from "
                "remote.photos r where r.photo_id = photos.photo_id) "
                "where status != 'done' and photo_id in "
                "(select photo_id from remote.photos where status = 'missing')").rowcount
    finally:
        conn.execute("detach database remote")
    return {"s3_copies_added": added, "marked_missing": missing}


def pull_manifest(conn, work_dir: Path) -> dict:
    """Download the instance's manifest and merge it in (see merge_manifest)."""
    work_dir.mkdir(parents=True, exist_ok=True)
    local = work_dir / "manifest-from-s3.sqlite"
    s3_client().download_file(bucket(), MANIFEST_KEY, str(local))
    return merge_manifest(conn, local)


def backup(conn, log=print) -> dict:
    """Copy what can't be re-derived cheaply to s3://<bucket>/backup/<date>/: a manifest
    snapshot, the embeddings and the reports."""
    from datetime import date
    s3, b = s3_client(), bucket()
    prefix = f"backup/{date.today().isoformat()}/"
    snap = snapshot(conn, config.DATA_DIR / "manifest-backup.sqlite")
    files = [(snap, prefix + "manifest.sqlite")]
    for folder in ("embeddings", "reports"):
        root = config.DATA_DIR / folder
        if root.is_dir():
            files += [(p, prefix + p.relative_to(config.DATA_DIR).as_posix())
                      for p in root.rglob("*") if p.is_file()]
    total = 0
    for path, key in files:
        s3.upload_file(str(path), b, key)
        total += path.stat().st_size
    log(f"backed up {len(files)} files, {total / 2**20:.0f} MB, to s3://{b}/{prefix}")
    return {"files": len(files), "bytes": total, "prefix": f"s3://{b}/{prefix}"}


def s3_checkpoint(conn, url: str):
    """A callable that snapshots the manifest and uploads it to `url` (s3://bucket/key)."""
    from .storage import parse_s3_url
    bucket, key = parse_s3_url(url)
    key = key.rstrip("/")
    client = s3_client()
    snap_path = config.DATA_DIR / "manifest-checkpoint.sqlite"

    def checkpoint() -> None:
        snapshot(conn, snap_path)
        client.upload_file(str(snap_path), bucket, key)
    return checkpoint


POLICY_DIR = config.REPO_ROOT / "deploy" / "aws"


def render_policy(template: str) -> str:
    """An IAM policy template with this deployment's bucket, region and role filled in."""
    text = (POLICY_DIR / template).read_text(encoding="utf-8")
    return (text.replace("{{BUCKET}}", bucket()).replace("{{REGION}}", region())
                .replace("{{INSTANCE_ROLE}}", instance_role()))


# ---------------------------------------------------------------------------
# The GPU trainer: embeds the large photos in S3, compares, uploads, shuts down.

TRAINER_AMI_PARAMETER = ("/aws/service/deeplearning/ami/x86_64/"
                         "base-oss-nvidia-driver-gpu-amazon-linux-2023/latest/ami-id")
# 1 NVIDIA L4 (24 GB), 4 vCPUs: the On-Demand G quota granted in us-east-2 (4 vCPU,
# 2026-10-07) fits only this size; g6.2xlarge (8 vCPUs, faster JPEG decoding) needs more.
TRAINER_INSTANCE_TYPE = "g6.xlarge"

TRAINER_USER_DATA = """#!/bin/bash
set -uo pipefail
BUCKET={bucket}
RUN=runs/{run_id}
LOG=/var/log/mv-train.log
exec > >(tee -a "$LOG") 2>&1
export AWS_DEFAULT_REGION={region}
# Backstop: power off after {backstop_minutes} minutes whatever happens.
shutdown -h +{backstop_minutes}
finish() {{
  aws s3 cp "$LOG" "s3://$BUCKET/$RUN/train.log" || true
  shutdown -h now
}}
trap finish EXIT
( while sleep 900; do aws s3 cp "$LOG" "s3://$BUCKET/$RUN/train.log" >/dev/null 2>&1; done ) &
nvidia-smi || {{ echo "no GPU visible"; exit 1; }}
dnf install -y -q python3.11 python3.11-pip python3.11-devel
mkdir -p /opt/mv/data && cd /opt/mv
aws s3 cp "s3://$BUCKET/$RUN/{code_key}" code.tar.gz
tar xzf code.tar.gz
python3.11 -m venv .venv
# Pinned, hash-checked packages (requirements/trainer.txt: torch from PyPI with its CUDA
# runtime; the Base AMI has the driver and no torch). The project runs from src/.
.venv/bin/pip install -q --require-hashes -r requirements/trainer.txt || exit 1
.venv/bin/python -c "import sys, torch; ok = torch.cuda.is_available(); \\
print('torch', torch.__version__, 'CUDA', torch.version.cuda, 'GPU', ok and torch.cuda.get_device_name(0)); \\
sys.exit(0 if ok else 1)" || {{ echo "torch cannot use the GPU (driver older than its CUDA?)"; exit 1; }}
# The run's own copy of the manifest; the downloader's shared one is never touched.
aws s3 cp "s3://$BUCKET/$RUN/manifest-in.sqlite" data/manifest.sqlite
{picek_ids_cmd}{release_cmd}# iNat's family per genus, beside the manifest where labels look for it (taxonomy.py);
# without it the run labels families with .org's, as the laptop would not.
mkdir -p data/taxonomy
aws s3 cp "s3://$BUCKET/$RUN/{taxonomy_key}" data/taxonomy/inat_genera.sqlite \\
  || echo "no iNat taxonomy for this run: families are .org's"
export HF_HOME=/opt/mv/hf
# The commit this code was archived from (there is no .git here to ask).
export MV_CODE_VERSION={code_version}
# The job stops itself after {stop_hours} h, between batches, and uploads what it
# finished; `timeout` is only the hard backstop at the time limit.
MV_DATA_DIR=/opt/mv/data PYTHONPATH=/opt/mv/src PYTHONUNBUFFERED=1 timeout {job_seconds} \\
  .venv/bin/python -m mycomap_vision.cli aws-train-job \\
  --run-id {run_id} --backbones {backbones} --methods {methods} --size {size} \\
  --test-days {test_days} --stop-after-hours {stop_hours} \\
  --source "s3://$BUCKET"{finetune_arg}{picek_arg}{sample_arg}{spot_arg}{resume_arg}{release_run_arg}{train_arg}
"""


TAXONOMY_KEY = "taxonomy/inat_genera.sqlite"


def ship_taxonomy(s3, bucket_name: str, run_id: str, log=print) -> bool:
    """Send the iNat taxonomy cache with the run, so the instance labels families and
    one-word names as this laptop does. A run without it falls back to .org's families,
    which is said loudly rather than refused."""
    from . import taxonomy
    src = taxonomy.cache_path()
    if not src.is_file():
        log(f"WARNING: no iNat taxonomy at {src}: this run labels families with .org's. "
            "Run `mv fetch-taxonomy` first to use iNaturalist's.")
        return False
    copy = config.DATA_DIR / "taxonomy-upload.sqlite"
    with sqlite3.connect(src) as live, sqlite3.connect(copy) as out:
        live.backup(out)                       # a consistent copy, even mid-write
    s3.upload_file(str(copy), bucket_name, f"runs/{run_id}/{TAXONOMY_KEY}")
    log(f"Uploaded the iNat taxonomy for run {run_id}")
    return True


def render_trainer_user_data(run_id: str, backbones: list[str], methods: list[str],
                             max_hours: float, bucket_name: str, size: str = "large",
                             test_days: int = 28, finetune: list[str] | None = None,
                             sample_records: int | None = None,
                             code_version: str = "unknown", spot: bool = False,
                             resume: bool = False, code_key: str = "code.tar.gz",
                             picek: list[str] | None = None, picek_exclude: str = "match",
                             picek_labels_hash: str | None = None,
                             release: dict | None = None, seed: int = 0,
                             public_trainable_only: bool = False,
                             photo_exclusions_sha256: str | None = None,
                             photo_exclusion_reasons: list[str] | None = None,
                             photo_crops_sha256: str | None = None,
                             no_compare: bool = False) -> str:
    # The job is killed at max_hours, and stops itself STOP_MARGIN_HOURS before that so
    # it can upload what it finished; the backstop leaves 30 minutes on top for setup
    # and the log upload.
    from .trainer import STOP_MARGIN_HOURS
    if not re.fullmatch(r"[0-9a-f]{7,40}(-dirty)?|unknown", code_version):
        raise ValueError(f"not a commit sha: {code_version!r}")
    if not re.fullmatch(r"[A-Za-z0-9._-]+\.tar\.gz", code_key):
        raise ValueError(f"not a code archive name: {code_key!r}")
    stop = max(max_hours - STOP_MARGIN_HOURS, max_hours / 2)
    release_cmd, release_arg = "", ""
    if release:
        from .replications.fungitastic import dataset
        rid, sha = release["dataset_release"], release["manifest_sha256"]
        place_sha = release.get("place_cells_sha256")
        files = release.get("shipped") or ()
        if not re.fullmatch(r"[A-Za-z0-9._-]+", rid) or not re.fullmatch(r"[0-9a-f]{64}", sha):
            raise ValueError(f"not a release id / manifest hash: {rid!r} {sha!r}")
        if place_sha is not None and not re.fullmatch(r"[0-9a-f]{64}", place_sha):
            raise ValueError(f"not a place-counts hash: {place_sha!r}")
        if not files or "private.sqlite" in files or not all(
                dataset.SAFE_PATH.fullmatch(f) and ".." not in f.split("/") for f in files):
            raise ValueError(f"not a trainer copy's file list: {files!r}")
        here = f"data/{dataset.RELEASES_DIR}/{rid}"
        dirs = sorted({f"{here}/{f.rsplit('/', 1)[0]}" for f in files if "/" in f})
        release_cmd = ("# The dataset release the run trains on: every file but its "
                       "private part\n# (no coordinates, no owners), checked by "
                       "load_release(without_private=True).\n"
                       f"mkdir -p {' '.join([here, *dirs])}\n" + "".join(
                           f'aws s3 cp "s3://$BUCKET/$RUN/{RELEASE_PREFIX}{rid}/{f}" '
                           f"{here}/{f} || exit 1\n" for f in files))
        release_arg = (f" --picek-release {rid} --picek-release-manifest {sha}"
                       + (" --picek-allow-draft" if release.get("draft") else ""))
        if place_sha:
            release_cmd += ("# The place prior's counts, made on the laptop from the "
                            "release's places.\n"
                            f'aws s3 cp "s3://$BUCKET/$RUN/{PICEK_PLACE_KEY}" '
                            f"data/{PICEK_PLACE_KEY} || exit 1\n")
            release_arg += (f" --picek-place-cells data/{PICEK_PLACE_KEY}"
                            f" --picek-place-cells-sha256 {place_sha}")
    exclusions_arg = ""
    if photo_exclusions_sha256 is not None:
        if not (release and finetune) or picek:
            raise ValueError("a photo-exclusion list ships with a release fine-tune only")
        if not re.fullmatch(r"[0-9a-f]{64}", photo_exclusions_sha256):
            raise ValueError(f"not a photo-exclusion list hash: {photo_exclusions_sha256!r}")
        release_cmd += ("# The photos Human Feedback excluded: left out of the train split.\n"
                        f'aws s3 cp "s3://$BUCKET/$RUN/{PHOTO_EXCLUSIONS_KEY}" '
                        f"data/{PHOTO_EXCLUSIONS_KEY} || exit 1\n")
        exclusions_arg = (f" --exclude-photos data/{PHOTO_EXCLUSIONS_KEY}"
                          f" --exclude-photos-sha256 {photo_exclusions_sha256}")
        if photo_exclusion_reasons:
            if not all(re.fullmatch(r"[a-z][a-z_]*", r) for r in photo_exclusion_reasons):
                raise ValueError(f"not exclusion reasons: {photo_exclusion_reasons!r}")
            exclusions_arg += f" --exclude-photo-reasons {','.join(photo_exclusion_reasons)}"
    if photo_crops_sha256 is not None:
        if photo_exclusions_sha256 is None:
            raise ValueError("a specimen-crop list ships only with the photo-exclusion list "
                             "whose slip photos it crops")
        if not re.fullmatch(r"[0-9a-f]{64}", photo_crops_sha256):
            raise ValueError(f"not a crop list hash: {photo_crops_sha256!r}")
        release_cmd += ("# The specimen crops of the photos left out as field slips: extra views.\n"
                        f'aws s3 cp "s3://$BUCKET/$RUN/{PHOTO_CROPS_KEY}" '
                        f"data/{PHOTO_CROPS_KEY} || exit 1\n")
        exclusions_arg += (f" --photo-crops data/{PHOTO_CROPS_KEY}"
                           f" --photo-crops-sha256 {photo_crops_sha256}")
    return TRAINER_USER_DATA.format(
        bucket=bucket_name, run_id=run_id, region=config.setting("MV_AWS_REGION", "us-east-2"),
        backstop_minutes=int(max_hours * 60) + 30, job_seconds=int(max_hours * 3600),
        stop_hours=round(stop, 2), code_version=code_version, code_key=code_key,
        taxonomy_key=TAXONOMY_KEY,
        backbones=",".join(backbones) or "none", methods=",".join(methods), size=size,
        test_days=test_days,
        finetune_arg=f" --finetune {','.join(finetune)}" if finetune else "",
        picek_arg=(f" --picek {','.join(picek)} --picek-exclude-benchmarks {picek_exclude}"
                   + (" --picek-exclude-ids data/picek-exclude-ids.txt"
                      if picek_exclude == "all" else "")
                   + (f" --picek-labels-hash {picek_labels_hash}" if picek_labels_hash else "")
                   + release_arg
                   if picek else ""),
        release_cmd=release_cmd if (picek or finetune) else "",
        # The fine-tune trains on the shipped release too (its train split; compared on val).
        release_run_arg=(f" --release {release['dataset_release']} --release-manifest "
                         f"{release['manifest_sha256']}"
                         + (" --allow-draft" if release.get("draft") else "") + exclusions_arg
                         if release and finetune else ""),
        picek_ids_cmd=(f'aws s3 cp "s3://$BUCKET/$RUN/{PICEK_IDS_KEY}" '
                       "data/picek-exclude-ids.txt || exit 1\n"
                       if picek and picek_exclude == "all" else ""),
        sample_arg=f" --sample-records {int(sample_records)}" if sample_records else "",
        spot_arg=" --spot" if spot else "", resume_arg=" --resume" if resume else "",
        # The fine-tune's seed and photo policy (an int and a flag: nothing a shell reads).
        train_arg=(f" --seed {int(seed)}" if int(seed) else "")
        + (" --public-trainable-only" if public_trainable_only else "")
        + (" --no-compare" if no_compare else ""))


PICEK_IDS_KEY = "picek-exclude-ids.txt"
RELEASE_PREFIX = "release/"            # runs/<run>/release/<id>/<file>: what training needs
PICEK_LABELS_KEY = "picek-labels.json"
PICEK_PLACE_KEY = "picek-place-cells.json"   # retrain.place_cells_doc (a release run)
PHOTO_EXCLUSIONS_KEY = "photo-exclusions.tsv"  # --exclude-photos (a release fine-tune)
PHOTO_CROPS_KEY = "photo-crops.tsv"            # --photo-crops (with --exclude-photos)


def release_for_script(rel, place_doc: dict | None) -> dict:
    """What the instance script needs of a release: its cite(), the files it ships and
    the place counts' hash."""
    from .replications.fungitastic import dataset, retrain
    return {**dataset.cite(rel), "shipped": list(dataset.shipped_files(rel)),
            "place_cells_sha256": retrain.place_cells_sha256(place_doc)}


def picek_launch_labels(conn, store_location: str, size: str, test_days: int, exclude: str,
                        log=print, dry_run: bool = False, allowed_sources=None,
                        release=None, public_trainable_only: bool = False
                        ) -> tuple[dict, set[str] | None, dict | None]:
    """The labels a Picek run will train on, read now from this manifest (launch time),
    printed with the known label problems the manifest carries, the ids to ship when
    every benchmark is excluded, and (a release run) the place prior's counts, made here
    from the release's places since the instance gets no private.sqlite. The instance
    checks it trains on the same (labels_hash, the counts' sha256). A launch is refused
    unless every training and validation record comes from the run's allowed sources
    (retrain.require_allowed_sources; a dry run only warns)."""
    from .replications.fungitastic import retrain as picek
    if release is not None:
        # The release is the source of truth: its records, labels, splits and sources.
        picek.check_release_exclusion(release, exclude)
        if not release.has_private:
            raise ValueError(f"release {release.id} has no private.sqlite here: a launch "
                             "makes the place prior's counts from it, on the laptop")
        data = picek.build_data_from_release(conn, release, store_location, size,
                                             public_trainable_only=public_trainable_only)
        snap = picek.release_snapshot(release, data, exclude)
        log(picek.format_snapshot(snap))
        picek.require_allowed_sources(snap["record_sources"], dry_run=dry_run, log=log)
        return snap, None, picek.place_cells_doc(release, data)
    if exclude not in picek.EXCLUDE_MODES:
        raise ValueError(f"--picek-exclude-benchmarks is one of "
                         f"{', '.join(picek.EXCLUDE_MODES)}")
    ids = picek.exclusion_ids(conn, exclude)
    data = picek.build_data(conn, store_location, size, test_days,
                            picek.PicekConfig.val_days, exclude_ids=ids)
    snap = picek.label_snapshot(conn, data, exclude, allowed_sources)
    log(picek.format_snapshot(snap))
    problems = snap["known_label_problems"]
    if problems["label_conflict_records"] or problems["names_left_for_a_person"]["groups"]:
        log("WARNING: the manifest still carries known label problems (above). They are "
            "Vision's labels too, so both models see the same; launch only once the "
            "labelling is final (docs/PLAN.md, Picek replication, launch day).")
    if dry_run:                 # informational, laptop only: the audit file never ships
        audit = picek.audit_not_inat(config.DATA_DIR / picek.AUDIT_TSV,
                                     list(data.train_records) + list(data.val_records))
        if audit:
            log(f"Audit file ({picek.AUDIT_TSV.as_posix()}): {audit['not_inat']:,} of the "
                f"{audit['records']:,} training and validation records are listed with a "
                f"source other than iNaturalist ("
                + ", ".join(f"{s} {n:,}" for s, n in audit["by_source"].items())
                + f"); {audit['records'] - audit['listed']:,} not listed. Informational.")
    picek.require_allowed_sources(snap["record_sources"], dry_run=dry_run, log=log)
    return snap, ids, None


def check_release_photos(conn, rel, store_location: str, size: str) -> int:
    """For a run whose fine-tune trains on a dataset release, checked on the laptop before
    anything is paid for: not a test release, a val cutoff to hold the val split out, and
    every photo the release includes has a copy in the store at `size` with the sha256 the
    release recorded (MO photos too: they are read from their S3 keys). Returns how many
    photos it includes."""
    if rel.manifest.get("test_for"):
        raise ValueError(f"{rel.id} is a test release: never trained on")
    if not rel.val_cutoff:
        raise ValueError(f"{rel.id} records no val cutoff: nothing holds the val split out")
    # The instance keeps only the release's records (trainer.restrict_to_release) and refuses
    # a manifest that lacks any: say so here, before anything is paid for. A later export
    # removes records .org deleted (v1, 2026-10-14: 43 MO-number rows), so the live manifest
    # can stop covering an older release; launch from the manifest it was cut from.
    keys = {r[0] for r in rel.db.execute("select record_key from records where included = 1")}
    held = {r[0] for r in conn.execute("select observation_id from records")}
    gone = keys - held
    if gone:
        raise ValueError(f"{len(gone):,} records of release {rel.id} are not in this manifest "
                         f"(e.g. {sorted(gone)[:5]}): it changed after the cut. Launch with "
                         "--manifest <the manifest the release was cut from>")
    # The builder leaves the v2 test's finds out; a release built by older code may not have.
    from . import cutoff
    if late := cutoff.not_before(conn, keys):
        raise ValueError(f"{late:,} records of release {rel.id} were not first validated before "
                         f"{cutoff.S2}, the v2 test's cut-off: never trained on. Build the "
                         "release again with this code")
    rel.check_photos_match(conn)
    want = set(rel.photo_ids())
    have = {r[0] for r in conn.execute("select photo_id from photo_copies where store = ? and "
                                       "size = ?", (store_location, size))}
    missing = want - have
    if missing:
        raise ValueError(f"{len(missing):,} photos of release {rel.id} have no {size} copy in "
                         f"{store_location} (e.g. {sorted(missing)[:5]}): fetch them first")
    return len(want)


def release_photo_count(rel) -> int:
    """Every included photo of the release's train and val records: what an embed stage of a
    release run embeds, whatever a photo-exclusion list leaves out of training."""
    return rel.db.execute(
        "select count(*) from photos p join records r using (record_key) where p.included = 1 "
        "and r.included = 1 and r.split in ('train', 'val')").fetchone()[0]


def picek_cache_gb(picek: list[str] | None, photos: int) -> int:
    """Disk for the Picek photo caches a run asks for (preset@epochs@px): ~80 KB a photo
    at 440 px (measured: 76 KB), scaled by area for other sizes, plus 10% headroom."""
    from .replications.fungitastic.retrain import cache_of
    total = 0.0
    for spec in picek or []:
        px = cache_of(spec)
        if px:
            total += photos * 80e3 * (px / 440) ** 2 * 1.1 / 1e9
    return int(math.ceil(total))


def picek_checkpoint_gb(picek: list[str] | None) -> int:
    """Disk for a Picek stage's checkpoint, written after every epoch (fixed length or epoch
    rule): weights, optimizer momentum and the best epoch's weights, ~1.2 GB for BEiT-B with
    ~18,000 classes, twice while the new one is written; 4 GB per Picek stage."""
    return 4 * len(picek or [])


def spot_market_options(max_price: float | None = None) -> dict:
    """RunInstances' InstanceMarketOptions for a one-time Spot instance that AWS
    terminates (never stops or hibernates) when it takes the capacity back. With no
    max price the cap is the On-Demand price."""
    opts = {"SpotInstanceType": "one-time", "InstanceInterruptionBehavior": "terminate"}
    if max_price is not None:
        if not float(max_price) > 0:
            raise ValueError("--spot-max-price must be above 0 (dollars an hour)")
        opts["MaxPrice"] = f"{float(max_price):.4f}"
    return {"MarketType": "spot", "SpotOptions": opts}


def trainer_instance_args(run_id: str, ami: str, user_data: str, instance_type: str,
                          root_device: str, snapshot_gb: int, spot: bool = False,
                          spot_max_price: float | None = None, extra_gb: int = 0) -> dict:
    """Like the downloader's, with a disk big enough for the image plus model weights and
    embeddings (~1.2 GB per 1024-wide backbone), plus `extra_gb` (a Picek photo cache,
    picek_cache_gb). `spot`: a one-time Spot instance (its Spot request carries the
    project tag too) instead of On-Demand."""
    if spot_max_price is not None and not spot:
        raise ValueError("--spot-max-price needs --spot")
    args = run_instance_args(run_id, ami, user_data, instance_type)
    args["TagSpecifications"] = [
        {"ResourceType": spec["ResourceType"],
         "Tags": [t if t["Key"] != "Name" else {"Key": "Name", "Value": f"mv-trainer-{run_id}"}
                  for t in spec["Tags"]]}
        for spec in args["TagSpecifications"]]
    args["BlockDeviceMappings"] = [{"DeviceName": root_device,
                                    "Ebs": {"VolumeSize": max(snapshot_gb, 1) + 60
                                            + max(int(extra_gb), 0),
                                            "VolumeType": "gp3", "DeleteOnTermination": True}}]
    if spot:
        args["InstanceMarketOptions"] = spot_market_options(spot_max_price)
        args["TagSpecifications"].append({"ResourceType": "spot-instances-request",
                                          "Tags": args["TagSpecifications"][0]["Tags"]})
    return args


# Why EC2 refused to start the instance, said plainly. Nothing runs and nothing is
# billed; the run's code (and manifest) in S3 cost next to nothing.
LAUNCH_ERRORS = {
    "InsufficientInstanceCapacity":
        "AWS has no {type} free right now in the zone it picked{market}. Try again in a "
        "while (capacity comes and goes), or another --instance-type.",
    "MaxSpotInstanceCountExceeded":
        "the account's Spot quota is used up or still 0: Service Quotas -> Amazon EC2 -> "
        "\"All G and VT Spot Instance Requests\" (vCPUs; a {type} needs {vcpus}). An "
        "increase request may still be pending.",
    "SpotMaxPriceTooLow":
        "the Spot price for {type} is above --spot-max-price. Raise it, or leave it out "
        "(the cap is then the On-Demand price).",
    "VcpuLimitExceeded":
        "the account's {quota} quota is too low for a {type} ({vcpus} vCPUs): Service "
        "Quotas -> Amazon EC2 -> \"{quota}\". An increase request may still be pending.",
}
INSTANCE_VCPUS = {"g6.xlarge": 4, "g6.2xlarge": 8, "g6.4xlarge": 16, "g5.xlarge": 4,
                  "g5.2xlarge": 8}


class LaunchRefused(RuntimeError):
    """EC2 would not start the instance; the message says why and what to do."""


def start_instance(ec2, args: dict, run_id: str) -> dict:
    """ec2.run_instances(**args), with a capacity, quota or price refusal explained."""
    from botocore.exceptions import ClientError
    try:
        return ec2.run_instances(**args)
    except ClientError as e:
        code = e.response.get("Error", {}).get("Code", "")
        if code not in LAUNCH_ERRORS:
            raise
        spot = "InstanceMarketOptions" in args
        itype = args.get("InstanceType", "?")
        why = LAUNCH_ERRORS[code].format(
            type=itype, vcpus=INSTANCE_VCPUS.get(itype, "several"),
            market=" for Spot" if spot else "",
            quota="All G and VT Spot Instance Requests" if spot
            else "Running On-Demand G and VT instances")
        if code == "VcpuLimitExceeded" and not spot:
            why += " Or launch on Spot (--spot) if that quota is granted."
        raise LaunchRefused(f"EC2 refused to start run {run_id} ({code}): {why} Nothing is "
                            f"running. AWS said: {e.response.get('Error', {}).get('Message')}"
                            ) from e


def check_trainer_request(conn, backbones: list[str], methods: list[str], size: str,
                          store_location: str, finetune: list[str] | None = None,
                          picek: list[str] | None = None) -> int:
    """Refuse a run that can't do anything useful, before anything is paid for. Returns
    how many photos there are to embed. A manifest whose records hold a benchmark's
    held-out record (holdouts.py) is never shipped to a trainer."""
    from . import holdouts, models
    holdouts.check_clean(conn, "the trainer run")
    from .evaluate import METHODS
    if not backbones and not picek:
        raise ValueError("name at least one backbone (or a --picek preset)")
    for b in backbones:
        models.resolve_spec(b)
    if not methods:
        raise ValueError("name at least one method")
    names = {models.storage_name(b) for b in backbones}
    for f in finetune or []:
        if models.storage_name(f) not in names:
            raise ValueError(f"fine-tuning {f} needs it in --backbones too: its embeddings "
                             "seed the classifier and are the before-and-after baseline")
    for m in methods:
        if m not in METHODS:
            raise ValueError(f"unknown method {m!r}: {', '.join(METHODS)}")
    from .replications.fungitastic.retrain import parse_spec
    for spec in picek or []:
        parse_spec(spec)                      # a known preset, a sane epoch count
    n = conn.execute("select count(*) from photo_copies where store = ? and size = ?",
                     (store_location, size)).fetchone()[0]
    if not n:
        raise ValueError(f"the manifest lists no {size} photos in {store_location}; "
                         "run mv aws-pull-manifest first")
    return n


def photos_for_estimate(conn, photos: int, size: str, store_location: str,
                        sample_records: int | None) -> int:
    """How many photos a run will handle: all of them, or a rehearsal's share."""
    if not sample_records:
        return photos
    records = conn.execute(
        "select count(distinct op.observation_id) from observation_photos op "
        "join photo_copies c on c.photo_id = op.photo_id where c.store = ? and c.size = ?",
        (store_location, size)).fetchone()[0]
    return round(photos * min(1.0, sample_records / max(records, 1)))


def check_resume_release(run_id: str, prev: dict, rel) -> None:
    """A run that trained on a dataset release resumes only on that same release (named
    again with --release, the laptop's verified copy), and a run that did not, without one:
    the instance's block checkpoint is refused anyway if its labels differ, but this says
    so before anything is paid for."""
    ran_on = (prev.get("dataset_release") or {}).get("release_hash")
    if ran_on and rel is None:
        raise ValueError(f"run {run_id} trained on dataset release "
                         f"{prev['dataset_release'].get('dataset_release')} (release_hash "
                         f"{ran_on[:12]}): resume it with --release "
                         f"{prev['dataset_release'].get('dataset_release')}")
    if rel is not None and ran_on != rel.release_hash:
        raise ValueError(f"run {run_id} did not train on release {rel.id} (release_hash "
                         f"{rel.release_hash[:12]}; the run's: {str(ran_on)[:12] or 'none'}): "
                         "a run resumes only on its own release")


def check_run_time(est: dict, max_hours: float, allow_over_time: bool = False,
                   log=print) -> None:
    """Refuse a run the time limit would cut short, unless allowed; warn when it's tight."""
    from .trainer import STOP_MARGIN_HOURS
    total, usable = est["total_hours"], max_hours - STOP_MARGIN_HOURS
    if total > usable:
        msg = (f"the run needs about {total} h, and --max-hours {max_hours} leaves {usable:.2f} h "
               "before it stops itself")
        if not allow_over_time:
            raise ValueError(f"{msg}. Raise --max-hours, drop backbones, or pass "
                             "--allow-over-time to run it anyway (it stops at the limit and "
                             "keeps the stages it finished).")
        log(f"WARNING: {msg}; the last stages will not finish (--allow-over-time).")
    elif total > 0.8 * usable:
        log(f"Note: the estimate ({total} h) is close to the limit ({usable:.2f} h usable).")


SPOT_NOTE = ("Spot: AWS may take the instance back with 2 minutes' notice. The stage "
             "under way is then dropped, the finished ones are kept in S3 (progress.json "
             "says \"interrupted\"), and `mv aws-launch-trainer --resume {run}` runs the rest.")


def read_s3_json(s3, bucket_name: str, key: str) -> dict | None:
    from botocore.exceptions import ClientError
    try:
        return json.loads(s3.get_object(Bucket=bucket_name, Key=key)["Body"].read())
    except ClientError:
        return None


def live_trainer_instances(ec2, run_id: str) -> list[str]:
    """Instances of this run that are still starting or running (they may still write
    to runs/<run>/)."""
    resp = ec2.describe_instances(Filters=[
        {"Name": "tag:Name", "Values": [f"mv-trainer-{run_id}"]},
        {"Name": "instance-state-name", "Values": ["pending", "running", "stopping"]}])
    return [i["InstanceId"] for r in resp.get("Reservations", []) for i in r.get("Instances", [])]


def launch_trainer(conn, backbones: list[str], methods: list[str], size: str = "large",
                   max_hours: float = 24, instance_type: str = TRAINER_INSTANCE_TYPE,
                   test_days: int = 28, finetune: list[str] | None = None,
                   sample_records: int | None = None, allow_over_time: bool = False,
                   allow_dirty: bool = False, allow_unpushed: bool = False,
                   spot: bool = False, spot_max_price: float | None = None,
                   resume: str | None = None, picek: list[str] | None = None,
                   picek_exclude: str = "match", dry_run: bool = False,
                   dry_run_dir: Path | None = None, ec2_check: bool = False,
                   release: str | None = None, allow_draft: bool = False,
                   seed: int = 0, public_trainable_only: bool = False,
                   exclude_photos: str | Path | None = None,
                   exclude_photo_reasons: list[str] | None = None,
                   photo_crops: str | Path | None = None, no_compare: bool = False,
                   log=print) -> dict:
    """Check the request, the time it needs and the commit it ships, all before anything
    is paid for; then upload the code and the manifest and start the instance.

    `seed`: the fine-tune's random seed (paper E22: a second seed). `public_trainable_only`
    (paper E23, the public model): the fine-tune learns only from photos the released
    weights may learn from (CC including NC, or permission granted); it needs `release`
    and `finetune`. Both are recorded in the run and kept by --resume.

    `exclude_photos` (paper E35): a Human Feedback photo-exclusion export; its excluded
    photos leave training and the reference (Release.use_photo_exclusions; val queries
    are never changed); `exclude_photo_reasons` keeps only rows with those reasons (one
    E35 arm). It needs `release` and `finetune`, not a Picek preset; the file ships with
    the run, pinned by its sha256, and the instance applies it again. Not resumable yet.

    `photo_crops`: a Recovered labels crop export (mv feedback export-photo-crops); each crop
    of a photo the exclusion list leaves out as a field slip becomes an extra view of its
    record (Release.use_photo_crops: trained on, and embedded into the reference by every
    embed stage). It needs `exclude_photos`, ships pinned by its sha256 like it, and the
    instance applies it again. Not resumable yet.

    `no_compare`: no comparison at the end of the run (trainer.run_job). A release fine-tune
    whose release holds no val record is refused without it: there is nothing to compare
    on (the v2 beta trains on every record and reports no accuracy).

    `release`: the Picek stage trains on that dataset release (docs/dataset-release.md),
    verified (every file against MANIFEST.json) before anything else; a draft needs
    `allow_draft`. Its labels_hash is the run's labels identity, its MANIFEST hash is
    recorded, and every release file but private.sqlite ships with the run
    (dataset.shipped_files: release.sqlite, MANIFEST.json, SHA256SUMS, DATASET_CARD.md),
    with the place prior's counts made here from the release's places; the instance
    verifies them again (load_release(without_private=True)) before its first stage.

    `spot`: a one-time Spot instance instead of On-Demand (`spot_max_price` in dollars an
    hour; none = the On-Demand price). `resume`: continue that run instead of starting a
    new one: same run id, its own backbones, fine-tunes, methods and manifest; the
    stages it finished are restored on the instance and only the others run (and are
    all the estimate counts).

    `dry_run`: everything a launch checks and builds, with nothing sent and no instance:
    the code archive, the instance script, the manifest copy and the Picek label snapshot
    go into a local folder (`dry_run_dir`), the archive is checked for what the instance
    needs, and the EC2 request is printed. Nothing goes to S3. With `ec2_check` the request
    is also sent to EC2 with DryRun=True (needs `aws login`; checks permissions, quota and
    the AMI; no instance, no cost)."""
    from . import trainer
    from .models import storage_name
    if spot_max_price is not None and not spot:
        raise ValueError("--spot-max-price needs --spot")
    if int(seed) < 0:
        raise ValueError(f"--seed is a whole number from 0, not {seed!r}")
    if public_trainable_only and not resume and not (release and (finetune or picek)):
        raise ValueError("--public-trainable-only trains the fine-tune (or the Picek recipe) "
                         "on a dataset release's public-trainable photos: give --release and "
                         "--finetune or --picek")
    if exclude_photo_reasons and not exclude_photos:
        raise ValueError("--exclude-photo-reasons chooses rows of --exclude-photos: give both")
    if exclude_photos and (resume or picek or not (release and finetune)):
        raise ValueError("--exclude-photos leaves photos out of a release fine-tune: give "
                         "--release and --finetune, with no --picek and no --resume")
    if photo_crops and not exclude_photos:
        raise ValueError("--photo-crops adds crops of photos left out as field slips: give "
                         "the --exclude-photos list that leaves them out")
    rel = None
    if release:
        from .replications.fungitastic import dataset
        if not isinstance(release, str):          # already opened (cli._dataset_release)
            release = release.id
        if not picek and not finetune and not resume:
            raise ValueError("--release trains from a dataset release: name --finetune "
                             "and/or a --picek preset")
        if sample_records:
            raise ValueError("--release trains on the whole release; for a rehearsal cut a "
                             "small draft release and pass --allow-draft")
        rel = dataset.load(release, allow_draft)          # mv dataset verify, first of all
        log(f"Dataset release {rel.id}{' (DRAFT)' if rel.manifest.get('draft') else ''}: "
            f"verified (MANIFEST {dataset.manifest_sha256(rel)[:12]}, "
            f"labels {rel.labels_hash[:12]})")
    exclusions_sha = None
    if exclude_photos:
        exclusions_sha = hashlib.sha256(Path(exclude_photos).read_bytes()).hexdigest()
        x = rel.use_photo_exclusions(exclude_photos, exclusions_sha, exclude_photo_reasons)
        out_, gone = x["photos_left_out"], x["records_left_with_no_photo"]
        log(f"Photo exclusions {x['file']} (sha256 {exclusions_sha[:12]}, reasons "
            f"{x['reasons']}): {out_['train']:,} train photos left out of training and the "
            f"reference ({gone['train']:,} records left with none), {out_['val']:,} val photos "
            f"left out of a train + val reference only (val queries unchanged); "
            f"{x['not_in_release']:,} not in {rel.id}")
    crops_sha = None
    if photo_crops:
        crops_sha = hashlib.sha256(Path(photo_crops).read_bytes()).hexdigest()
        c = rel.use_photo_crops(photo_crops, crops_sha)
        if not c["crops_used"]:
            raise ValueError(f"--photo-crops {c['file']}: no crop is of a photo this run leaves "
                             f"out as a field slip ({c['not_used']}); nothing to add")
        log(f"Specimen crops {c['file']} (sha256 {crops_sha[:12]}): {c['crops_used']:,} of "
            f"{c['crops_listed']:,} added as extra views ({c['photos']:,} slip photos, "
            f"{c['records']:,} records, {c['records_kept_by_crops_alone']:,} of them kept in "
            f"by their crops alone); not used: {c['not_used'] or 'none'}")
    if rel is not None and finetune and not no_compare and not rel.records("val"):
        raise ValueError(f"release {rel.id} holds no val record: the run would have nothing "
                         "to compare on. Give --no-compare (a model trained on every record "
                         "reports no accuracy)")
    b = bucket()
    done: set = set()
    prev = None
    if resume:
        prev = read_s3_json(s3_client(), b, trainer.run_prefix(resume) + trainer.PROGRESS_FILE) \
            or read_s3_json(s3_client(), b, trainer.run_prefix(resume) + trainer.RESULT_FILE)
        if prev is None:
            raise ValueError(f"run {resume} has no progress.json in s3://{b}/: nothing to "
                             "resume (launch a new run)")
        if trainer.run_summary(prev)["complete"]:
            raise ValueError(f"run {resume} is complete: nothing to resume")
        req = trainer.resume_request(prev)
        backbones, finetune, methods = req["backbones"], req["finetune"], req["methods"]
        picek = req.get("picek") or []
        picek_exclude = req.get("picek_exclude_benchmarks") or "match"
        size, test_days, sample_records, done = (req["size"], req["test_days"],
                                                 req["sample_records"], req["done"])
        seed, public_trainable_only = req["seed"], req["public_trainable_only"]
        log(f"Resuming run {resume} (state {prev.get('state')}, last written "
            f"{prev.get('updated_at')}): its own backbones {', '.join(backbones)}, "
            f"fine-tune {', '.join(finetune) or 'none'}, methods {', '.join(methods)}, "
            f"{size} photos and its own manifest")
        check_resume_release(resume, prev, rel)
        if (prev.get("dataset_release") or {}).get("photo_exclusions"):
            raise ValueError(f"run {resume} left photos out (--exclude-photos), which a resume "
                             "does not carry yet: launch a new run")
        if rel is not None and not picek and not finetune:
            raise ValueError(f"run {resume} trains nothing from a release: resume it without "
                             "--release")
    photos = check_trainer_request(conn, backbones, methods, size, f"s3://{b}/", finetune,
                                   picek)
    if rel is not None and finetune:
        photos = check_release_photos(conn, rel, f"s3://{b}/", size)
        log(f"  the fine-tune trains on {rel.id}'s train split, "
            + ("with no comparison (--no-compare)" if no_compare
               else f"compared on val (after {rel.val_cutoff})")
            + f": {photos:,} photos, every one in S3 as the release hashed it")
        if public_trainable_only:
            public = len(rel.photo_ids(("train",), public_trainable_only=True))
            log(f"  public-trainable photos only: {public:,} of the train split's "
                f"{len(rel.photo_ids(('train',))):,} (CC including NC, or permission granted)")
    if finetune:
        log(f"  fine-tune seed {int(seed)}")
    names = [storage_name(x) for x in backbones]
    ft = [storage_name(x) for x in finetune or []]
    plan = trainer.plan_stages(names, ft, resume or "<run>", picek)
    left = [s for s in plan if (s.kind, s.name) not in done]
    if resume and not left:
        raise ValueError(f"every stage of run {resume} is done; only its comparison is "
                         "missing: pull it and run mv compare on the laptop")
    if done:
        log(f"  already done, restored on the instance: "
            f"{', '.join(f'{k} {n}' for k, n in sorted(done))}")
    est_photos = photos_for_estimate(conn, photos, size, f"s3://{b}/", sample_records)
    train_photos = None
    if rel is not None and finetune:
        # An embed stage embeds every photo of the release's records, the ones the exclusion
        # list leaves out of training too, and every crop; the fine-tune learns from the
        # train split's photos left in, and the crops (extra views).
        crops = rel.photo_crops["crops_used"] if rel.photo_crops else 0
        est_photos = release_photo_count(rel) + crops
        train_photos = len(rel.photo_ids(("train",),
                                         public_trainable_only=public_trainable_only)) + crops
    picek_photos = None
    if rel is not None and picek:      # the recipe trains and validates on the release's splits
        picek_photos = len(rel.photo_ids(("train", "val"),
                                         public_trainable_only=public_trainable_only))
        picek_photos = round(picek_photos * est_photos / max(photos, 1))   # a rehearsal's share
    est = trainer.estimate(left, est_photos,
                           epochs_done=trainer.checkpoint_epochs(prev) if prev else None,
                           picek_photos=picek_photos, compare=not no_compare,
                           train_photos=train_photos)
    log(trainer.format_estimate(est))
    check_run_time(est, max_hours, allow_over_time, log)
    labels, exclude_ids, place_doc = (picek_launch_labels(conn, f"s3://{b}/", size,
                                                          test_days, picek_exclude, log,
                                                          dry_run=dry_run, release=rel,
                                                          public_trainable_only=public_trainable_only)
                                      if picek else (None, None, None))
    labels_hash = labels["labels_hash"] if labels else None
    sha = release_commit(allow_dirty=allow_dirty, allow_unpushed=allow_unpushed, log=log)
    if dry_run:
        return dry_run_launch(conn, sha, names, methods, max_hours, b, size, test_days, ft,
                              sample_records, spot, spot_max_price, instance_type, picek,
                              picek_exclude, labels, exclude_ids, photos, est,
                              dry_run_dir, ec2_check, log, rel, place_doc, seed=seed,
                              public_trainable_only=public_trainable_only,
                              exclude_photos=exclude_photos, exclusions_sha=exclusions_sha,
                              exclusion_reasons=exclude_photo_reasons,
                              photo_crops=photo_crops, crops_sha=crops_sha,
                              no_compare=no_compare)
    if prev is not None and prev.get("code_version") not in (None, sha):
        log(f"Note: run {resume} ran commit {str(prev.get('code_version'))[:10]}; the rest "
            f"runs commit {sha[:10]} (both are recorded in progress.json)")
    sess = session()
    s3, ec2, ssm = s3_client(), sess.client("ec2"), sess.client("ssm")
    if resume:
        run_id = resume
        busy = live_trainer_instances(ec2, run_id)
        if busy:
            raise ValueError(f"run {run_id} still has a live instance ({', '.join(busy)}): it "
                             "may still write to its folder. Wait until it has terminated.")
        from botocore.exceptions import ClientError
        try:
            s3.head_object(Bucket=b, Key=f"runs/{run_id}/manifest-in.sqlite")
        except ClientError:
            raise ValueError(f"run {run_id} has no manifest-in.sqlite left in S3 to resume "
                             "from; launch a new run") from None
        attempt = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
        code_key = f"code-resume-{attempt}.tar.gz"
        s3.put_object(Bucket=b, Key=f"runs/{run_id}/{code_key}", Body=code_tarball(sha))
        log(f"Uploaded commit {sha[:10]} to resume run {run_id}; it keeps the run's own "
            f"manifest ({photos:,} {size} photos in S3)")
    else:
        run_id = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
        code_key = "code.tar.gz"
        s3.put_object(Bucket=b, Key=f"runs/{run_id}/{code_key}", Body=code_tarball(sha))
        snap = shippable_snapshot(conn, config.DATA_DIR / "manifest-upload.sqlite")
        s3.upload_file(str(snap), b, f"runs/{run_id}/manifest-in.sqlite")
        log(f"Uploaded commit {sha[:10]} and the manifest for run {run_id} "
            f"({photos:,} {size} photos in S3)")
        ship_taxonomy(s3, b, run_id, log)
    if rel is not None:
        from .replications.fungitastic import dataset
        shipped = dataset.shipped_files(rel)
        for f in shipped:
            s3.upload_file(str(rel.folder / f), b, f"runs/{run_id}/{RELEASE_PREFIX}{rel.id}/{f}")
        log(f"Uploaded release {rel.id} ({', '.join(shipped)}; not private.sqlite)")
        if place_doc is not None:
            s3.put_object(Bucket=b, Key=f"runs/{run_id}/{PICEK_PLACE_KEY}",
                          Body=json.dumps(place_doc, sort_keys=True).encode())
        if exclusions_sha is not None:
            s3.upload_file(str(exclude_photos), b, f"runs/{run_id}/{PHOTO_EXCLUSIONS_KEY}")
            log(f"Uploaded the photo-exclusion list (sha256 {exclusions_sha[:12]})")
        if crops_sha is not None:
            s3.upload_file(str(photo_crops), b, f"runs/{run_id}/{PHOTO_CROPS_KEY}")
            log(f"Uploaded the specimen-crop list (sha256 {crops_sha[:12]})")
    if picek:
        s3.put_object(Bucket=b, Key=f"runs/{run_id}/{PICEK_LABELS_KEY}",
                      Body=json.dumps(labels, indent=2).encode())
        if exclude_ids is not None:
            s3.put_object(Bucket=b, Key=f"runs/{run_id}/{PICEK_IDS_KEY}",
                          Body="\n".join(sorted(exclude_ids)).encode())
    if spot:
        log(SPOT_NOTE.format(run=run_id))
    ami = ssm.get_parameter(Name=TRAINER_AMI_PARAMETER)["Parameter"]["Value"]
    image = ec2.describe_images(ImageIds=[ami])["Images"][0]
    root = image["RootDeviceName"]
    snapshot_gb = next((m["Ebs"]["VolumeSize"] for m in image["BlockDeviceMappings"]
                        if m.get("DeviceName") == root and "Ebs" in m), 100)
    user_data = render_trainer_user_data(run_id, names, methods, max_hours, b, size, test_days,
                                         ft, sample_records, code_version=sha, spot=spot,
                                         resume=bool(resume), code_key=code_key,
                                         picek=picek, picek_exclude=picek_exclude,
                                         picek_labels_hash=labels_hash,
                                         release=release_for_script(rel, place_doc)
                                         if rel else None, seed=seed,
                                         public_trainable_only=public_trainable_only,
                                         photo_exclusions_sha256=exclusions_sha,
                                         photo_exclusion_reasons=exclude_photo_reasons,
                                         photo_crops_sha256=crops_sha, no_compare=no_compare)
    resp = start_instance(ec2, trainer_instance_args(run_id, ami, user_data, instance_type,
                                                     root, snapshot_gb, spot, spot_max_price,
                                                     extra_gb=picek_cache_gb(picek, photos)
                                                     + picek_checkpoint_gb(picek)),
                          run_id)
    return {"run_id": run_id, "instance_id": resp["Instances"][0]["InstanceId"],
            "instance_type": instance_type, "market": "spot" if spot else "on-demand",
            "spot_max_price": spot_max_price, "resumed": bool(resume),
            "region": region(), "backbones": names,
            "finetune": ft, "picek": list(picek or []), "methods": methods,
            "picek_exclude_benchmarks": picek_exclude if picek else None,
            "picek_labels": labels,
            "dataset_release": dataset.cite(rel) if rel else None,
            "sample_records": sample_records, "seed": int(seed),
            "public_trainable_only": bool(public_trainable_only),
            "code_version": sha, "max_hours": max_hours, "estimate_hours": est["total_hours"],
            "no_compare": bool(no_compare),
            "log": f"s3://{b}/runs/{run_id}/train.log",
            "progress": f"s3://{b}/runs/{run_id}/progress.json"}


TRAINER_NEEDS = ("pyproject.toml", "requirements/trainer.txt", "src/mycomap_vision/cli.py",
                 "src/mycomap_vision/trainer.py")
# A Picek run (--picek) also needs the replication's code (replications/fungitastic/README.md).
PICEK_NEEDS = tuple(f"src/mycomap_vision/replications/fungitastic/{f}"
                    for f in ("__init__.py", "presets.py", "retrain.py", "dataset.py"))


def check_code_archive(body: bytes, picek: list[str] | None = None) -> dict:
    """What the instance will unpack: refuse an archive without what the run needs (the
    trainer, its pinned requirements, the replication's retrain code for a Picek run) and
    report the pins that matter for a Picek run (timm, torch, torchvision)."""
    with tarfile.open(fileobj=io.BytesIO(body), mode="r:gz") as t:
        names = set(t.getnames())
        need = list(TRAINER_NEEDS) + (list(PICEK_NEEDS) if picek else [])
        missing = [n for n in need if n not in names]
        if missing:
            raise RuntimeError(f"the code archive lacks {', '.join(missing)}: this commit can't "
                               "run that job")
        reqs = t.extractfile("requirements/trainer.txt").read().decode("utf-8")
    pins = dict(re.findall(r"^(timm|torch|torchvision|pillow)==([^\s\\]+)", reqs, re.M))
    if picek and "timm" not in pins:
        raise RuntimeError("requirements/trainer.txt pins no timm: the Picek run needs it")
    return {"files": len(names), "pins": pins}


def dry_run_launch(conn, sha: str, names: list[str], methods: list[str], max_hours: float,
                   bucket_name: str, size: str, test_days: int, ft: list[str],
                   sample_records, spot: bool, spot_max_price, instance_type: str,
                   picek: list[str] | None, picek_exclude: str, labels: dict | None,
                   exclude_ids, photos: int, est: dict, dest: Path | None,
                   ec2_check: bool, log=print, rel=None, place_doc: dict | None = None,
                   seed: int = 0, public_trainable_only: bool = False,
                   exclude_photos=None, exclusions_sha: str | None = None,
                   exclusion_reasons: list[str] | None = None, photo_crops=None,
                   crops_sha: str | None = None, no_compare: bool = False) -> dict:
    """The rest of launch_trainer with nothing sent (see its `dry_run`)."""
    from .replications.fungitastic import dataset
    run_id = "dry-run-" + datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    dest = Path(dest or config.DATA_DIR / "aws" / run_id)
    dest.mkdir(parents=True, exist_ok=True)
    body = code_tarball(sha)
    (dest / "code.tar.gz").write_bytes(body)
    archive = check_code_archive(body, picek)
    user_data = render_trainer_user_data(run_id, names, methods, max_hours, bucket_name, size,
                                         test_days, ft, sample_records, code_version=sha,
                                         spot=spot, picek=picek, picek_exclude=picek_exclude,
                                         picek_labels_hash=labels["labels_hash"] if labels
                                         else None, release=release_for_script(rel, place_doc)
                                         if rel else None, seed=seed,
                                         public_trainable_only=public_trainable_only,
                                         photo_exclusions_sha256=exclusions_sha,
                                         photo_exclusion_reasons=exclusion_reasons,
                                         photo_crops_sha256=crops_sha, no_compare=no_compare)
    if exclusions_sha is not None:
        (dest / PHOTO_EXCLUSIONS_KEY).write_bytes(Path(exclude_photos).read_bytes())
    if crops_sha is not None:
        (dest / PHOTO_CROPS_KEY).write_bytes(Path(photo_crops).read_bytes())
    if rel is not None:
        import shutil as _sh
        shipped = dest / "release" / rel.id
        for f in dataset.shipped_files(rel):
            (shipped / f).parent.mkdir(parents=True, exist_ok=True)
            _sh.copyfile(rel.folder / f, shipped / f)
    if place_doc is not None:
        (dest / PICEK_PLACE_KEY).write_text(json.dumps(place_doc, sort_keys=True),
                                            encoding="utf-8")
    (dest / "user-data.sh").write_text(user_data, encoding="utf-8", newline="\n")
    syntax = None
    import shutil
    if shutil.which("bash"):
        r = subprocess.run(["bash", "-n"], input=user_data.encode(), capture_output=True,
                           timeout=60)
        if r.returncode:
            raise RuntimeError("the instance script is not valid bash: "
                               + r.stderr.decode(errors="replace"))
        syntax = "bash -n: ok"
    snap = shippable_snapshot(conn, dest / "manifest-in.sqlite")
    if labels is not None:
        (dest / PICEK_LABELS_KEY).write_text(json.dumps(labels, indent=2), encoding="utf-8")
    if exclude_ids is not None:
        (dest / PICEK_IDS_KEY).write_text("\n".join(sorted(exclude_ids)), encoding="utf-8")
    ami, root, snapshot_gb, ec2 = "<looked up at launch>", "/dev/sda1", 75, None
    if ec2_check:
        sess = session()
        ec2, ssm = sess.client("ec2"), sess.client("ssm")
        ami = ssm.get_parameter(Name=TRAINER_AMI_PARAMETER)["Parameter"]["Value"]
        image = ec2.describe_images(ImageIds=[ami])["Images"][0]
        root = image["RootDeviceName"]
        snapshot_gb = next((m["Ebs"]["VolumeSize"] for m in image["BlockDeviceMappings"]
                            if m.get("DeviceName") == root and "Ebs" in m), 100)
    args = trainer_instance_args(run_id, ami, user_data, instance_type, root, snapshot_gb, spot,
                                 spot_max_price, extra_gb=picek_cache_gb(picek, photos)
                                 + picek_checkpoint_gb(picek))
    shown = {**args, "UserData": f"<{len(user_data):,} characters: user-data.sh>"}
    (dest / "ec2-request.json").write_text(json.dumps(shown, indent=2), encoding="utf-8")
    ec2_result = "not sent (pass --ec2-check, after aws login, to ask EC2 with DryRun=True)"
    if ec2_check:
        from botocore.exceptions import ClientError
        try:
            ec2.run_instances(**args, DryRun=True)
            ec2_result = "unexpected: EC2 accepted a DryRun request without saying so"
        except ClientError as e:
            code = e.response.get("Error", {}).get("Code", "")
            ec2_result = ("ok: EC2 would start it (DryRunOperation)" if code == "DryRunOperation"
                          else f"REFUSED: {code}: {e.response.get('Error', {}).get('Message')}")
    out = {"dry_run": True, "folder": str(dest), "commit": sha, "code_archive": archive,
           "instance_script": syntax, "manifest_copy_mb": round(snap.stat().st_size / 2**20),
           "picek": list(picek or []), "picek_exclude_benchmarks": picek_exclude if picek
           else None, "picek_labels": labels,
           "dataset_release": dataset.cite(rel) if rel else None,
           "release_shipped": [f"release/{rel.id}/{f}" for f in dataset.shipped_files(rel)]
           if rel else None,
           "place_cells": None if place_doc is None else {
               "file": PICEK_PLACE_KEY, "cells": len(place_doc["cells"]),
               "sha256": _place_sha(place_doc)},
           "seed": int(seed), "public_trainable_only": bool(public_trainable_only),
           "estimate_hours": est["total_hours"], "estimate": est,
           "no_compare": bool(no_compare),
           "instance_type": instance_type, "disk_gb": args["BlockDeviceMappings"][0]["Ebs"][
               "VolumeSize"], "ec2_request": str(dest / "ec2-request.json"), "ec2": ec2_result,
           "sent": "nothing: no S3 upload, no instance"}
    log(f"DRY RUN: nothing sent. Folder {dest}; EC2: {ec2_result}")
    return out


def _place_sha(doc: dict) -> str:
    from .replications.fungitastic import retrain
    return retrain.place_cells_sha256(doc)


def pull_trainer(conn, run_id: str, log=print) -> dict:
    """Download a trainer run and merge it (see trainer.merge_results): the whole run when
    result.json is there, otherwise the stages progress.json says are done (a run stopped
    by its time limit, killed, or still going). What is missing is reported, and a
    backbone the run didn't finish never replaces the local embeddings."""
    from botocore.exceptions import ClientError

    from . import trainer
    s3, b = s3_client(), bucket()
    prefix = trainer.run_prefix(run_id)
    work = config.DATA_DIR / "aws" / f"run-{run_id}"
    work.mkdir(parents=True, exist_ok=True)

    def fetch(name: str) -> Path | None:
        try:
            s3.download_file(b, prefix + name, str(work / name))
            return work / name
        except ClientError:
            return None

    doc = source = None
    for name in (trainer.RESULT_FILE, trainer.PROGRESS_FILE):
        path = fetch(name)
        if path is not None:
            doc, source = json.loads(path.read_text(encoding="utf-8")), name
            break
    if doc is None:
        raise RuntimeError(f"run {run_id} has neither {trainer.RESULT_FILE} nor "
                           f"{trainer.PROGRESS_FILE}: not started yet, or it failed during "
                           f"setup (see s3://{b}/{prefix}train.log)")
    summary = trainer.run_summary(doc)
    if not summary["complete"]:
        log(f"run {run_id} is NOT complete (state: {summary.get('state')}, last written "
            f"{doc.get('updated_at') or doc.get('finished_at')}); bringing home only the "
            f"stages it finished: {', '.join(summary['done']) or 'none'}")
        for m in summary["missing"]:
            log(f"  missing: {m['stage']} ({m['status']}{': ' + m['why'] if m['why'] else ''})")
        if summary["missing"]:
            still = summary.get("state") in ("running", "comparing")
            log(f"  to run only the missing stages{' once its instance has gone' if still else ''}"
                f": mv aws-launch-trainer --resume {run_id}")
    index = fetch(trainer.INDEX_FILE) or fetch("manifest-out.sqlite")
    if index is None:
        raise RuntimeError(f"run {run_id} has no {trainer.INDEX_FILE} yet: no stage finished")
    staged = work / "embeddings"
    wanted = [(f"embeddings/{n}/", staged / n) for n in summary["embedded"]]
    wanted += [(f"models/{n}.", work / "models") for n in summary["finetuned"]]
    wanted += [("reports/", config.REPORTS_DIR), ("skipped/", work / "skipped")]
    for sub, dest_root in wanted:
        for page in s3.get_paginator("list_objects_v2").paginate(Bucket=b, Prefix=prefix + sub):
            for obj in page.get("Contents", []):
                dest = dest_root / obj["Key"].rsplit("/", 1)[-1]
                if dest.exists() and dest.stat().st_size == obj["Size"]:
                    continue
                dest.parent.mkdir(parents=True, exist_ok=True)
                s3.download_file(b, obj["Key"], str(dest))
    log(f"downloaded run {run_id} (commit {summary.get('code_version')}); merging")
    merged = trainer.merge_results(conn, index, staged, doc)
    for name, why in merged["refused"].items():
        log(f"NOT merged: {name}: {why} (local embeddings left as they were)")
    (work / "pulled.json").write_text(json.dumps(
        {**merged, "pulled_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
         "from": source},
        indent=2), encoding="utf-8")
    return merged
