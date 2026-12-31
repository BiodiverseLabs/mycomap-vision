"""`mv` command line."""

from __future__ import annotations

import argparse
import csv
import functools
import json
import sqlite3
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from . import config, inat, manifest, photos, records
from .storage import open_store


def cmd_export_records(conn, args) -> None:
    print("Exporting green records from mycomap.org (read-only)...")
    print(json.dumps(records.export_records(conn), indent=2))


def cmd_fetch_inat(conn, args) -> None:
    print("Fetching iNat metadata...")
    stats = inat.fetch_all(conn, refresh=args.refresh, north_america_only=not args.all_regions,
                           limit=args.limit)
    print(json.dumps(stats, indent=2))


def cmd_record_sources(conn, args) -> None:
    """What the export would do to record sources (a dry run), or do it (--apply)."""
    from . import sources
    print("Reading green records and their sources from mycomap.org (read-only)...")
    text = records.fetch_export()
    exported_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    recs = records.build_records(records.parse_export(text), exported_at)
    by_source = {s: sum(r["source"] == s for r in recs) for s in sources.SOURCES}
    out = {"migrated_already": sources.migrated(conn), "records_by_source": by_source,
           "excluded_from_vision": {s: by_source[s] for s in sources.EXCLUDED}}
    if not out["migrated_already"]:
        plan = sources.plan_legacy(conn, recs)
        out["wrong_sourced_records"] = len(plan["wrong_records"])
        out["wrong_sourced_by_source"] = plan["by_source"]
        out["wrong_photos_to_unlink"] = plan["wrong_photos"]
    if args.apply:
        out["export"] = records.save_records(conn, recs)
    else:
        out["note"] = "dry run: nothing changed. --apply exports and migrates."
    print(json.dumps(out, indent=2))


def cmd_fetch_mo(conn, args) -> None:
    from . import mo
    print("Fetching Mushroom Observer image lists, licences and owners (read-only, 5 s apart)...")
    stats = mo.fetch_all(conn, refresh=args.refresh, north_america_only=not args.all_regions,
                         limit=args.limit)
    stats["relicensed"] = mo.relicense(conn)
    stats["licences"] = mo.licence_report(conn)
    print(json.dumps(stats, indent=2))


def cmd_mo_image_list(conn, args) -> None:
    """The MO images to ask for (a CSV for whoever makes the zip from MO's image store)."""
    from . import mo
    rows = mo.image_list(conn, args.store, args.size, north_america_only=not args.all_regions)
    with open(args.out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=mo.IMAGE_LIST_COLUMNS)
        w.writeheader()
        w.writerows(rows)
    print(json.dumps({"images": len(rows), "out": args.out}, indent=2))


def cmd_import_mo_zip(conn, args) -> None:
    from . import mo
    store = open_store(args.dest, config.DATA_DIR)
    print(json.dumps(mo.import_zip(conn, Path(args.zip), store, size=args.size,
                                   max_side=args.max_side or None), indent=2))


def cmd_download_photos(conn, args) -> None:
    store = open_store(args.dest, config.DATA_DIR)
    checkpoint = None
    if args.checkpoint_to:
        from .aws import s3_checkpoint
        checkpoint = s3_checkpoint(conn, args.checkpoint_to)
    print(f"Downloading {args.size} photos to {store.location}...")
    stats = photos.download_all(conn, store, size=args.size,
                                north_america_only=not args.all_regions, limit=args.limit,
                                max_hours=args.max_hours, checkpoint=checkpoint,
                                random_order=args.random, record_sample=args.record_sample,
                                held_at=args.held_at,
                                hosts=(photos.OPEN_DATA_HOST,) if args.open_data_only else None,
                                policies=photos.default_policies(args.static_day_gb))
    stats["gb"] = round(stats["bytes"] / photos.GB, 2)
    print(json.dumps(stats, indent=2))


def cmd_adopt_benchmark_photos(conn, args) -> None:
    """A development benchmark's own downloaded photos as ordinary copies (photos.py)."""
    print(json.dumps(photos.adopt_benchmark_photos(conn, args.benchmark), indent=2))


def cmd_copy_photos(conn, args) -> None:
    source = open_store(args.source, config.DATA_DIR)
    dest = open_store(args.dest, config.DATA_DIR)
    print(f"Copying {args.size} photos from {source.location} to {dest.location}...")
    stats = photos.copy_photos(conn, source, dest, args.size, held_at=args.held_at)
    stats["gb"] = round(stats["bytes"] / photos.GB, 2)
    print(json.dumps(stats, indent=2))


def status_report(conn) -> dict:
    q = lambda sql: conn.execute(sql).fetchone()[0]  # noqa: E731
    out = {
        "records": q("select count(*) from records"),
        "records_north_america": q("select count(*) from records where north_america = 1"),
        "records_label_conflicts": q("select count(*) from records where label_conflict = 1"),
        "inat_fetched": q("select count(*) from inat_observations where status = 'ok'"),
        "inat_missing": q("select count(*) from inat_observations where status = 'missing'"),
        "photos": q("select count(*) from photos"),
    }
    out["records_by_source"] = dict(conn.execute(
        "select source, count(*) from records group by 1").fetchall())
    from .sources import migrated
    out["record_sources_migrated"] = migrated(conn)
    out["photos_by_status"] = dict(conn.execute(
        "select status, count(*) from photos group by 1").fetchall())
    out["photos_by_license"] = dict(conn.execute(
        "select license_class, count(*) from photos group by 1").fetchall())
    out["downloaded_gb"] = round((q("select coalesce(sum(bytes), 0) from photos") or 0)
                                 / photos.GB, 2)
    return out


def cmd_aws_launch_downloader(conn, args) -> None:
    from . import aws
    print(json.dumps(aws.launch_downloader(conn, size=args.size, max_hours=args.max_hours,
                                           instance_type=args.instance_type,
                                           static_day_gb=args.static_day_gb), indent=2))


def cmd_aws_policies(conn, args) -> None:
    """Print the IAM policies with this deployment's bucket, region and role filled in."""
    from . import aws
    for name in ("instance-policy.template.json", "ops-policy.template.json",
                 "box-policy.template.json"):
        print(f"=== {name.replace('.template', '')}")
        print(aws.render_policy(name))


def cmd_aws_pull_manifest(conn, args) -> None:
    from . import aws
    print(json.dumps(aws.pull_manifest(conn, config.DATA_DIR / "aws"), indent=2))


def cmd_aws_backup(conn, args) -> None:
    from . import aws
    print(json.dumps(aws.backup(conn), indent=2))


def _split(v: str) -> list[str]:
    return [x.strip() for x in v.split(",") if x.strip()]


def launch_manifest_copy(path: str):
    """A connection to a private copy of `path` (--manifest): the launch reads and may
    write its own copy, never the file given (a release's frozen manifest keeps its
    sha256). The copy is <data>/manifest-launch.sqlite, replaced at each launch."""
    import sqlite3
    from pathlib import Path
    src_path = Path(path)
    if not src_path.is_file():
        raise SystemExit(f"--manifest: no manifest at {src_path}")
    dest = config.DATA_DIR / "manifest-launch.sqlite"
    for p in (dest, dest.with_name(dest.name + "-wal"), dest.with_name(dest.name + "-shm")):
        p.unlink(missing_ok=True)
    src = sqlite3.connect(src_path.resolve().as_uri() + "?mode=ro", uri=True)
    out = sqlite3.connect(dest)
    try:
        src.backup(out)
    finally:
        out.close()
        src.close()
    return manifest.connect(dest)


def cmd_aws_launch_trainer(conn, args) -> None:
    from . import aws
    if getattr(args, "manifest", None):
        if args.resume:
            raise SystemExit("--manifest starts a run from that manifest; --resume keeps the "
                             "run's own (leave out --manifest)")
        conn = launch_manifest_copy(args.manifest)
        print(f"launching from a copy of {args.manifest}")
    finetune = [] if args.finetune.strip().lower() == "none" else _split(args.finetune)
    if args.resume:
        chosen = [f"--{k.replace('_', '-')}" for k in RUN_OWN_OPTIONS
                  if getattr(args, k) != args.parser_defaults[k]]
        if chosen:
            print(f"--resume keeps the run's own settings; ignoring {', '.join(chosen)}",
                  file=sys.stderr)
    backbones = [] if args.backbones.strip().lower() == "none" else _split(args.backbones)
    print(json.dumps(aws.launch_trainer(conn, backbones, _split(args.methods),
                                        size=args.size, max_hours=args.max_hours,
                                        instance_type=args.instance_type,
                                        test_days=args.test_days, finetune=finetune,
                                        sample_records=args.sample_records,
                                        allow_over_time=args.allow_over_time,
                                        allow_dirty=args.allow_dirty,
                                        allow_unpushed=args.allow_unpushed,
                                        spot=args.spot, spot_max_price=args.spot_max_price,
                                        resume=args.resume, picek=_split(args.picek),
                                        picek_exclude=args.picek_exclude_benchmarks,
                                        dry_run=args.dry_run, ec2_check=args.ec2_check,
                                        release=_dataset_release(args),
                                        allow_draft=args.allow_draft, seed=args.seed,
                                        public_trainable_only=args.public_trainable_only,
                                        exclude_photos=args.exclude_photos,
                                        exclude_photo_reasons=_split(
                                            args.exclude_photo_reasons or ""),
                                        photo_crops=args.photo_crops,
                                        no_compare=args.no_compare),
                     indent=2))


# What a resumed run takes from the run itself, not from the command line.
RUN_OWN_OPTIONS = ("backbones", "methods", "size", "test_days", "finetune", "sample_records",
                   "picek", "picek_exclude_benchmarks", "seed", "public_trainable_only")


def trainer_release(args):
    """On the instance: the release shipped with the run (no private.sqlite), checked
    file by file and refused unless its MANIFEST.json is the one the launch recorded."""
    if not getattr(args, "release", None):
        return None
    from .replications.fungitastic import dataset
    rel = dataset.load(args.release, args.allow_draft, without_private=True,
                       expect_manifest_sha256=args.release_manifest)
    if getattr(args, "exclude_photos", None):
        # The launch's photo-exclusion list, shipped with the run and pinned by its sha256.
        print(json.dumps({"photo_exclusions": rel.use_photo_exclusions(
            args.exclude_photos, args.exclude_photos_sha256,
            _split(getattr(args, "exclude_photo_reasons", None) or ""))}))
    if getattr(args, "photo_crops", None):
        # The launch's specimen crops (extra views of slip-excluded photos), pinned the same way.
        print(json.dumps({"photo_crops": rel.use_photo_crops(args.photo_crops,
                                                             args.photo_crops_sha256)}))
    return rel


def cmd_aws_train_job(conn, args) -> None:
    """Runs on the trainer instance (see aws.TRAINER_USER_DATA)."""
    from . import trainer
    from .storage import S3Store
    store = S3Store(args.source)
    should_stop = trainer.deadline(args.stop_after_hours)
    watcher = None
    if args.spot:
        from .spot import SpotWatcher
        watcher = SpotWatcher().start()
        print("Spot instance: watching for an interruption notice every "
              f"{watcher.interval:.0f} s")

    def upload(path, key):
        store.client.upload_file(str(path), store.bucket, key)
    backbones = [] if args.backbones.strip().lower() == "none" else _split(args.backbones)
    out = trainer.run_job(conn, store, backbones, _split(args.methods), upload,
                          args.run_id, size=args.size, test_days=args.test_days,
                          batch_size=args.batch_size, readers=args.readers,
                          finetune=_split(args.finetune), sample_records=args.sample_records,
                          picek=_split(args.picek), should_stop=should_stop,
                          picek_exclude=args.picek_exclude_benchmarks,
                          picek_ids_file=args.picek_exclude_ids,
                          picek_labels_hash=args.picek_labels_hash, interrupted=watcher,
                          picek_release=args.picek_release,
                          picek_release_manifest=args.picek_release_manifest,
                          picek_allow_draft=args.picek_allow_draft,
                          picek_place_cells=args.picek_place_cells,
                          picek_place_cells_sha256=args.picek_place_cells_sha256,
                          resume=trainer.RunFiles(store.client, store.bucket)
                          if args.resume else None, release=trainer_release(args),
                          seed=args.seed, public_trainable_only=args.public_trainable_only,
                          no_compare=getattr(args, "no_compare", False))
    if watcher is not None:
        watcher.stop()
    print(json.dumps(out, indent=2))
    if out["comparison_id"]:
        from . import evaluate
        print_scoreboard(evaluate.scoreboard(conn, out["comparison_id"]))


def cmd_manifest_freeze(conn, args) -> None:
    """A consistent, fixed copy of the manifest for a release cut: the LOO exclusion list is
    written against it and `mv aws-launch-dataset-build --manifest` ships it unchanged."""
    from pathlib import Path

    from . import dataset_release as dr
    from .manifest import snapshot
    out = Path(args.out)
    if out.exists():
        raise SystemExit(f"{out} exists: a freeze copy is never overwritten")
    snapshot(conn, out)
    print(json.dumps({"manifest": str(out), "bytes": out.stat().st_size,
                      "sha256": dr.sha256_file(out),
                      "records": conn.execute("select count(*) from records").fetchone()[0]},
                     indent=2))


def cmd_aws_launch_dataset_build(conn, args) -> None:
    from pathlib import Path

    from . import aws_dataset
    print(json.dumps(aws_dataset.launch(
        conn, args.name, args.freeze_approved, val_weeks=args.val_weeks,
        val_cutoff=args.val_cutoff, review_files=[Path(p) for p in args.exclusions],
        loo_exclusions=Path(args.loo_exclusions) if args.loo_exclusions else None,
        no_loo_exclusions=args.no_loo_exclusions,
        manifest_path=Path(args.manifest) if args.manifest else None,
        instance_type=args.instance_type, max_hours=args.max_hours,
        allow_dirty=args.allow_dirty, allow_unpushed=args.allow_unpushed), indent=2))


def cmd_aws_launch_dhash_index(args) -> None:
    from . import aws_dataset
    print(json.dumps(aws_dataset.launch_dhash_index(
        args.id, instance_type=args.instance_type, max_hours=args.max_hours,
        allow_dirty=args.allow_dirty, allow_unpushed=args.allow_unpushed), indent=2))


def cmd_aws_dataset_build_job(args) -> None:
    """Runs on the dataset-build instance (aws_dataset.USER_DATA)."""
    from pathlib import Path

    from . import aws, aws_dataset
    request = json.loads(Path(args.request).read_text(encoding="utf-8"))
    out = aws_dataset.run_build_job(args.build_id, request, aws.s3_client(), args.bucket)
    print(json.dumps(out, indent=2))


def cmd_int8_check(conn, args) -> None:
    """Would int8 reference vectors change the answers? (quantize.py)"""
    from . import models, quantize
    rel = _dataset_release(args)
    r = quantize.check(conn, models.storage_name(args.backbone), rel, _split(args.methods))
    print(json.dumps(r, indent=2) if args.json else quantize.format_check(r))


def cmd_export_onnx(conn, args) -> None:
    """The served model's image tower as ONNX, for MV_EMBED_ONNX (onnxtower.py)."""
    from pathlib import Path

    from . import models, onnxtower
    from .finetune import models_dir
    name = models.storage_name(args.backbone)
    out = Path(args.out) if args.out else models_dir()
    backbone = models.load_backbone(args.backbone)
    meta = onnxtower.export(backbone, name, out, onnxtower.source_weights_of(name, models_dir()),
                            precision=args.precision)
    print(json.dumps(meta, indent=2))


def cmd_standard_summary(conn, args) -> None:
    """Steve's standard tables for a saved comparison (standard_report.py)."""
    from . import standard_report
    s = standard_report.summary(conn, args.comparison)
    print(json.dumps(s, indent=2) if args.json else standard_report.format_summary(s))


def cmd_model_sanity(conn, args) -> None:
    """The pre-declared sanity gate before a new model is served (sanity.py)."""
    import io

    from PIL import Image

    from . import sanity
    rel = _dataset_release(args)
    if rel is None:
        raise SystemExit("--release: the dataset release the model was trained on")
    r = sanity.run(conn, args.backbone, rel, args.comparison, method=args.method)
    if args.cpu_photos:
        store = open_store(args.source, config.DATA_DIR)
        val = set(rel.photo_ids(splits=("val",)))
        paths = conn.execute("select photo_id, path from photo_copies where store = ? and "
                             "size = 'large' order by photo_id", (store.location,)).fetchall()
        picked = [p for pid, p in paths if pid in val][:args.cpu_photos]
        images = [Image.open(io.BytesIO(store.get(p))).convert("RGB") for p in picked]
        r["checks"].append(sanity.cpu_check(conn, args.backbone, rel, images, args.method))
        r["passed"] = all(c["ok"] for c in r["checks"])
    print(sanity.format_result(r))
    if args.json:
        print(json.dumps(r, indent=2))
    if not r["passed"]:
        raise SystemExit(1)


def cmd_aws_pull_trainer(conn, args) -> None:
    from . import aws, evaluate
    out = aws.pull_trainer(conn, args.run)
    print(json.dumps(out, indent=2))
    if out["comparison_id"]:
        print_scoreboard(evaluate.scoreboard(conn, out["comparison_id"]))


def cmd_finetune(conn, args) -> None:
    """Fine-tune on this machine (a smoke test on the sample; full runs go to AWS)."""
    from datetime import datetime

    from . import finetune, models
    base = models.storage_name(args.base)
    name = args.name or f"{base}-ft-{datetime.now():%Y%m%d-%H%M%S}"
    cfg = finetune.FinetuneConfig(epochs=args.epochs, blocks=args.blocks,
                                  batch_size=args.batch_size, workers=args.workers,
                                  max_steps=args.max_steps)
    meta = finetune.finetune(conn, base, open_store(args.source, config.DATA_DIR), args.size,
                             name, cfg, test_days=args.test_days,
                             release=_dataset_release(args))
    print(json.dumps(meta, indent=2))
    print(f"next: mv embed --backbone {name} --size {args.size}, then mv compare "
          f"--backbones {base},{name}")


def cmd_embed(conn, args) -> None:
    from . import embed, models
    name = models.storage_name(args.backbone)
    models.resolve_spec(args.backbone)          # fail early on an unknown backbone
    store = open_store(args.source, config.DATA_DIR)
    todo = embed.photos_to_embed(conn, name, args.size, store.location,
                                 str(config.DATA_DIR), not args.all_regions, args.limit)
    print(f"{len(todo):,} {args.size} photos to embed with {name} from {store.location}")
    if not todo:
        return
    backbone = models.load_backbone(args.backbone)
    stats = embed.embed_photos(conn, store, backbone, todo,
                               config.DATA_DIR / "embeddings" / name,
                               batch_size=args.batch_size)
    print(json.dumps({**stats.__dict__, "skipped": stats.skipped[:20]}, indent=2))


def cmd_archive_embeddings(conn, args) -> None:
    from . import embed, models
    for b in _split(args.backbones):
        print(json.dumps(embed.archive_embeddings(conn, models.storage_name(b), args.label)))


def _read_only(path: Path) -> sqlite3.Connection:
    return sqlite3.connect(Path(path).resolve().as_uri() + "?mode=ro", uri=True)


def cmd_early_answers(args) -> None:
    """Answered before the DNA verdict (early_answers.py): the standard summary, deciding the
    answers whose records are green now, or a backfill from older stores (dry run unless
    --apply)."""
    from . import early_answers as ea
    store_path = Path(args.store) if args.store else ea.default_path()
    manifest_path = Path(args.manifest) if args.manifest else config.MANIFEST_PATH
    if args.action == "backfill":
        if not (args.answers or args.org_runs or args.org_sql):
            raise SystemExit("give --answers and/or --org-runs / --org-sql")
        store = ea.connect(store_path if args.apply else None)
        if not args.apply and store_path.is_file():
            with _read_only(store_path) as src:      # the dry run starts from what is kept
                src.backup(store)
        runs = None
        if args.org_runs:
            runs = [json.loads(line) for line in Path(args.org_runs).read_text(
                encoding="utf-8").splitlines() if line.strip().startswith("{")]
        elif args.org_sql:
            from .records import fetch_export, parse_export
            runs = parse_export(fetch_export(ea.ORG_RUNS_SQL))
        out = ea.backfill(store, Path(args.answers) if args.answers else None, runs,
                          apply=args.apply, default_model=args.org_model)
        if not args.apply:
            # What the rows would come to tonight, on this manifest: the dry run's store is
            # in memory, so it is filled here and dropped after.
            rows, _ = (ea.rows_from_answer_cache(Path(args.answers)) if args.answers
                       else ([], None))
            if runs is not None:
                versions = ea.models_by_version(Path(args.answers)) if args.answers else {}
                rows += ea.rows_from_org_runs(runs, versions, args.org_model)[0]
            with store:
                store.executemany(ea.INSERT, ea.without_repeats(rows, store))
            if manifest_path.is_file():
                manifest_conn = _read_only(manifest_path)
                try:
                    exact = None
                    if args.org_sql:
                        from .records import fetch_export
                        keys = sorted({ea._record_key(a["source"], a["observation_id"])
                                       for a in ea.first_answers(store)})
                        exact = ea.org_first_green(keys, fetch_export)
                    out["preview"] = ea.preview(store, manifest_conn, exact)
                finally:
                    manifest_conn.close()
        print(json.dumps(out, indent=2))
        if not args.apply:
            print("dry run: nothing was written (--apply keeps the new rows)", file=sys.stderr)
        return
    if not store_path.is_file():
        raise SystemExit(f"no kept answers at {store_path}")
    store = ea.connect(store_path)
    manifest_conn = _read_only(manifest_path) if manifest_path.is_file() else None
    try:
        if args.action == "score":
            if manifest_conn is None:
                raise SystemExit(f"no manifest at {manifest_path}")
            print(json.dumps(ea.score_pending(store, manifest_conn), indent=2))
            return
        groups = ea.report(store, manifest_conn)
        print(json.dumps(groups, indent=2) if args.json else ea.format_report(groups), end="")
    finally:
        store.close()
        if manifest_conn is not None:
            manifest_conn.close()


def cmd_gpu_worker(args) -> None:
    """Whether the GPU worker is locked out (homegpu.py), and letting it back in."""
    from . import homegpu
    path = Path(args.file) if args.file else homegpu.lock_path()
    found = homegpu.read_lock(path)
    if found is None:
        print(f"not locked out ({path} is not there)")
        return
    print(json.dumps(found, indent=1) if found else f"locked out; {path} can't be read")
    if args.action == "allow":
        path.replace(path.with_name(f"{path.stem}.allowed-{int(time.time())}.json"))
        print("let back in; the record is kept beside it. Its owner starts the worker again.")


def cmd_identify_log(args) -> None:
    """The identification log (identifylog.py): its rows per path, the first answer per
    observation for the paper, or a one-off, labelled import of what older stores hold."""
    from . import identifylog
    path = Path(args.log) if args.log else identifylog.default_path()
    if args.action == "import":
        if not (args.answers or args.runs):
            raise SystemExit("give --answers and/or --runs")
        log = identifylog.IdentifyLog(path, start=False)
        if args.answers:
            src = (Path(args.answers_file) if args.answers_file
                   else path.parent / "observation-answers.sqlite")
            n = identifylog.import_answers(log, src)
            print(f"{n} rows from {src} ({identifylog.FROM_ANSWERS}: first answered at or "
                  "before)")
        if args.runs:
            from . import runs as run_links
            store = run_links.from_setting(config.setting("MV_RUN_LINKS"), path.parent)
            if store is None:
                raise SystemExit("MV_RUN_LINKS is off here: no run links to read")
            n = identifylog.import_runs(log, path.parent / "site-runs.sqlite", store.get)
            print(f"{n} rows from the run links ({identifylog.FROM_RUNS}: at or before)")
        return
    if not path.is_file():
        raise SystemExit(f"no identification log at {path}")
    conn = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)
    try:
        if args.action == "first":
            since = None
            if args.since:
                at = datetime.fromisoformat(args.since.replace("Z", "+00:00"))
                since = (at if at.tzinfo else at.replace(tzinfo=timezone.utc)).timestamp()
            text = identifylog.as_tsv(identifylog.first_answers(conn, args.source, since))
            if args.out:
                Path(args.out).write_text(text, encoding="utf-8")
                print(f"wrote {args.out}", file=sys.stderr)
            else:
                sys.stdout.write(text)
        else:
            print(json.dumps(identifylog.summary(conn), indent=2))
    finally:
        conn.close()


def cmd_twin_groups(args) -> None:
    """Cross-post twin groups of a dataset release (twins.py): the file the record-grouped
    methods read. Reads only that release, its dHash index and the given lists."""
    from pathlib import Path

    from . import dhash, errata, twins
    from .dataset_release import load_release
    rel = load_release(args.release, allow_draft=args.allow_draft)
    skip = errata.read(Path(args.errata)).keys if args.errata else frozenset()
    splits = tuple(s.strip() for s in args.splits.split(",") if s.strip())
    groups = twins.release_groups(rel, dhash.load_index(dhash.index_path(rel.id)),
                         errata.read_photo_list(Path(args.exclude_photos)), skip, splits)
    print(json.dumps({**twins.write(groups, Path(args.out)), "release": rel.id,
                      "splits": list(splits), "errata": args.errata and Path(args.errata).name},
                     indent=2))


def cmd_fetch_synonymy(args) -> None:
    """mycomap.org's synonym list into Vision's state (org_synonymy.py): one GET, the held
    snapshot kept when the answer is unusable. Never opens the manifest; never fails."""
    from pathlib import Path

    from . import org_synonymy
    from .name_equiv import Synonymy
    result = org_synonymy.fetch(Path(args.out) if args.out else None, base_url=args.base_url)
    if result["kept"] != "none":
        try:
            syn = Synonymy.load(result["path"])
            result["one_to_one"] = {"usable": syn.usable, **syn.cite["skipped"]}
            result["sha256"] = syn.cite["sha256"]
        except (OSError, ValueError) as e:
            result["one_to_one"] = f"unreadable: {e}"[:300]
    print(json.dumps(result, indent=2))


def cmd_compare(conn, args) -> None:
    """Score several backbones and methods on the same test and reference photos."""
    from . import evaluate, models
    backbones = [models.storage_name(b.strip()) for b in args.backbones.split(",") if b.strip()]
    methods = [m.strip() for m in args.methods.split(",") if m.strip()]
    rel = _dataset_release(args)
    if getattr(args, "test_release", None):
        # Reference = the release's train + val, scored = its separate test release
        # (replications/fungitastic/release_eval.py): the Picek vs Vision report.
        from .dataset_release import load_release
        from .replications.fungitastic import release_eval
        if rel is None or args.into or args.max_test or args.reference != "all":
            raise SystemExit("--test-release needs --release <its base>; no --into or "
                             "--max-test, no --reference public-trainable (not built for a test release)")
        if args.synonymy:
            raise SystemExit("--synonymy is not built for --test-release")
        test_rel = load_release(args.test_release, allow_draft=args.allow_draft)
        result = release_eval.compare_on_test(conn, rel, test_rel, backbones, methods,
                                              name_scores=args.name_scores,
                                              sets=not args.no_sets, per_image=args.per_image)
    else:
        from . import twins
        synonymy = None
        if args.synonymy:
            from .name_equiv import Synonymy
            if not args.name_scores:
                raise SystemExit("--synonymy is a name score: add --name-scores")
            synonymy = Synonymy.load(args.synonymy)
            print(f"mycomap.org synonymy {synonymy.cite['file']} (sha256 "
                  f"{synonymy.cite['sha256'][:12]}, generated {synonymy.cite['generatedAt']}, "
                  f"fetched {synonymy.cite['fetchedAt']}): {synonymy.usable:,} of "
                  f"{synonymy.cite['names']:,} earlier names fold one-to-one")
        result = evaluate.compare(conn, backbones, methods, test_days=args.test_days,
                                  max_test=args.max_test, name_scores=args.name_scores,
                                  sets=not args.no_sets, per_image=args.per_image,
                                  into=args.into, release=rel,
                                  public_reference=args.reference == "public-trainable",
                                  answer_key=args.answer_key,
                                  twin_groups=twins.read(args.twins) if args.twins else None,
                                  twins_cite=twins.cite(args.twins) if args.twins else None,
                                  no_twins=args.no_twins, synonymy=synonymy)
    config.ensure_dirs()
    path = config.REPORTS_DIR / f"compare-{result['comparison_id']}.json"
    path.write_text(evaluate.format_report(result), encoding="utf-8")
    print_scoreboard(evaluate.scoreboard(conn, result["comparison_id"]))
    print(f"-> {path}")


def _dataset_release(args):
    """The dataset release named by --release (dataset_release.py), or None."""
    if not getattr(args, "release", None):
        return None
    from .dataset_release import load_release
    rel = load_release(args.release, allow_draft=args.allow_draft)
    print(f"dataset release {rel.id} (release_hash {rel.release_hash[:12]}, "
          f"reference_hash {rel.reference_hash[:12]})"
          + (" DRAFT" if rel.manifest["draft"] else ""))
    if getattr(args, "errata", None):
        from pathlib import Path

        from . import errata
        e = errata.read(Path(args.errata))
        rel.use_errata(e)
        print(f"erratum {e.file} (sha256 {e.sha256[:12]}): {len(e.keys):,} records left out")
    return rel


def cmd_dataset(args) -> None:
    """Dataset releases for research (dataset_release.py, docs/dataset-release.md). Runs
    without opening the manifest for writing: build reads a private copy of it."""
    from pathlib import Path

    from . import dataset_release as dr
    root = Path(args.root) if args.root else dr.ROOT
    if args.action == "build":
        name = args.name or dr.draft_id(suffix="-test" if args.test_for else "")
        if args.dry_run and not dr.is_draft(name):
            raise SystemExit("--dry-run builds a draft: leave out --name (or give dry-<stamp>)")
        reader = dr.default_store_reader() if args.derive != "none" else None
        print(("DRY RUN, not v1: " if dr.is_draft(name) else "") + f"building {name} ...")
        m = dr.build(name=name, manifest_path=Path(args.manifest) if args.manifest else None,
                     root=root, review_files=[Path(p) for p in args.exclusions],
                     recipes=dr.parse_list(args.recipes), derive_photos=args.derive,
                     val_cutoff=args.val_cutoff, val_weeks=args.val_weeks,
                     north_america_only=not args.all_regions,
                     freeze_approved=args.freeze_approved, test_for=args.test_for,
                     test_ids=Path(args.ids) if args.ids else None, store_reader=reader,
                     loo_exclusions=Path(args.loo_exclusions) if args.loo_exclusions else None,
                     no_loo_exclusions=args.no_loo_exclusions,
                     base_dhash=Path(args.base_dhash) if args.base_dhash else None,
                     twin_exclude_photos=Path(args.twin_exclude_photos)
                     if args.twin_exclude_photos else None)
        print(json.dumps({k: m.get(k) for k in ("id", "draft", "hashes", "counts", "splits",
                                                "photos_identical_to_base_dropped",
                                                "near_base")}, indent=2))
    elif args.action == "dhash-index":
        from . import dhash
        rel = dr.load_release(args.id, root, allow_draft=True)
        try:
            index = dhash.build_index(rel, dr.default_store_reader())
        finally:
            rel.close()
        path = dhash.save_index(index, Path(args.out) if args.out else dhash.index_path(args.id))
        print(json.dumps({"release": args.id, "photos": index["photos"], "index": str(path),
                          "sha256": dr.sha256_file(path)}, indent=2))
    elif args.action == "errata":
        from collections import Counter

        from . import errata, taxonomy
        reasons = dr.parse_list(args.reasons)
        unknown = set(reasons) - set(errata.REASONS)
        if unknown:
            raise SystemExit(f"unknown reasons {sorted(unknown)}; known: {errata.REASONS}")
        cache = taxonomy.cache_path()
        rel = dr.load_release(args.id, root, allow_draft=True)
        extra = {}
        try:
            # --base: a new revision carries the earlier erratum's rows unchanged.
            rows = errata.read_rows(Path(args.base)) if args.base else []
            if args.base:
                extra["base"] = {"file": Path(args.base).name,
                                 "sha256": dr.sha256_file(Path(args.base)), "records": len(rows)}
            if "mo_twin_as_inat" in reasons:
                listed = {r["key"] for r in rows}
                rows += [r for r in errata.mo_twin_rows(rel) if r["key"] not in listed]
            if "nonfungal_label" in reasons:
                tax = taxonomy.load(cache)
                if tax is None or not tax.outside:
                    raise SystemExit(f"{cache} holds no kingdoms yet: run `mv fetch-taxonomy`")
                rows += errata.nonfungal_rows(rel, tax, {r["key"] for r in rows})
            if "crosspost_twin" in reasons:
                from . import dhash
                ipath = Path(args.dhash_index) if args.dhash_index else dhash.index_path(rel.id)
                excl = (errata.read_photo_list(Path(args.exclude_photos))
                        if args.exclude_photos else frozenset())
                listed = {r["key"] for r in rows}
                rows += errata.crosspost_twin_rows(rel, dhash.load_index(ipath), excl, listed)
                extra["crosspost_twin"] = {
                    "dhash_index_sha256": dr.sha256_file(ipath),
                    "exclude_photos": ({"file": Path(args.exclude_photos).name,
                                        "sha256": dr.sha256_file(Path(args.exclude_photos)),
                                        "photos": len(excl)} if args.exclude_photos else None),
                    "max_bits": errata.TWIN_MAX_BITS,
                    "template_records": errata.TEMPLATE_RECORDS}
            included = {r[0] for r in rel.db.execute("select record_key from records "
                                                     "where included = 1")}
            split = dict(rel.db.execute("select record_key, split from records"))
        finally:
            rel.close()
        path = errata.write(rows, Path(args.out))
        print(json.dumps({
            "release": args.id, "records": len(rows),
            "by_reason": dict(Counter(r["reason"] for r in rows)),
            "included_by_reason_split": dict(Counter(
                f"{r['reason']}/{split.get(r['key'])}" for r in rows if r["key"] in included)),
            "taxonomy_cache_sha256": dr.sha256_file(cache)
            if "nonfungal_label" in reasons else None, **extra,
            "file": str(path), "sha256": dr.sha256_file(path)}, indent=2))
    elif args.action == "record-keys":
        from . import feedback
        rel = dr.load_release(args.id, root, allow_draft=False)
        try:
            print(json.dumps(feedback.write_record_keys(rel, Path(args.out)), indent=2))
        finally:
            rel.close()
    elif args.action == "label-vocabulary":
        from . import errata as errata_mod
        from . import name_equiv
        rel = dr.load_release(args.id, root, allow_draft=True)
        try:
            if args.errata:
                rel.use_errata(errata_mod.read(Path(args.errata)))
            print(json.dumps(name_equiv.write_label_vocabulary(rel, Path(args.out)), indent=2))
        finally:
            rel.close()
    elif args.action == "pull-dhash-index":
        from . import aws, aws_dataset
        path = aws_dataset.pull_dhash_index(args.id, aws.s3_client(), aws.bucket())
        print(json.dumps({"release": args.id, "index": str(path),
                          "sha256": dr.sha256_file(path)}, indent=2))
    elif args.action == "verify":
        print(json.dumps(dr.verify(args.id, root, photos=args.photos), indent=2))
    elif args.action == "derive":
        rel = dr.load_release(args.id, root, allow_draft=True)
        try:
            d = rel.derive(args.photo, args.recipe)
        finally:
            rel.close()
        if args.out:
            Path(args.out).write_bytes(d.body)
        print(json.dumps({"photo": args.photo, "recipe": args.recipe, "sha256": d.sha256,
                          "pixels_sha256": d.pixels_sha256, "width": d.width,
                          "height": d.height, "matches_release": True, "out": args.out},
                         indent=2))
    elif args.action == "diff":
        print(json.dumps(dr.diff(args.a, args.b, root), indent=2))
    elif args.action == "pull":
        from . import aws, dataset_s3
        dataset_s3.fetch_release(args.id, root, aws.s3_client(), aws.bucket(),
                                 include_private=True)
        print(json.dumps(dr.verify(args.id, root), indent=2))
    elif args.action == "upload":
        from . import aws, dataset_s3
        dr.load_release(args.id, root, allow_draft=True).close()     # checks every file
        print(json.dumps(dataset_s3.upload_release(args.id, root, aws.s3_client(), aws.bucket()),
                         indent=2))
    elif args.action == "public":
        m = dr.public_variant(args.id, root)
        print(json.dumps({k: m[k] for k in ("id", "hashes", "counts")}, indent=2))
    else:
        print(json.dumps(dr.show(args.id, root), indent=2))


def print_scoreboard(rows: list[dict]) -> None:
    pct = lambda v: "   -  " if v is None else f"{100 * v:5.1f}%"  # noqa: E731
    print(f"{'comparison':<24} {'backbone':<28} {'method':<13} {'species':>7} {'genus':>7} "
          f"{'family':>7} {'1st photo':>9}  test/ref")
    for r in rows:
        print(f"{r['comparison_id']:<24} {r['backbone']:<28} {r['method']:<13} "
              f"{pct(r['species_top1']):>7} {pct(r['genus_top1']):>7} {pct(r['family_top1']):>7} "
              f"{pct(r['species_top1_first_photo']):>9}  {r['n_test']}/{r['n_reference']}")


def cmd_screen(conn, args) -> None:
    """Embed several candidate backbones, then compare them with the baselines."""
    from . import evaluate, screening
    store = open_store(args.source, config.DATA_DIR)
    split = lambda v: [x.strip() for x in v.split(",") if x.strip()]  # noqa: E731
    result = screening.screen(conn, store, split(args.candidates), split(args.baselines),
                              size=args.size, methods=split(args.methods),
                              batch_size=args.batch_size)
    config.ensure_dirs()
    print(json.dumps({"embedded": result.embedded, "failed": result.failed,
                      "compared": result.compared}, indent=2))
    if result.comparison:
        print_scoreboard(evaluate.scoreboard(conn, result.comparison["comparison_id"]))


def cmd_inat_baseline(conn, args) -> None:
    """Score a saved comparison's test records with iNat's computer vision."""
    from . import evaluate, inat_cv
    client = inat_cv.InatClient(inat_cv.read_jwt(), config.DATA_DIR / "inat_cv_cache")
    result = inat_cv.run(conn, args.comparison, client)
    print(json.dumps({k: v for k, v in result.items() if k != "runs"}, indent=2))
    print_scoreboard(evaluate.scoreboard(conn, args.comparison))


def cmd_refresh(conn, args) -> None:
    """Export, fetch, new genera's taxonomy, download, embed and compare: the weekly loop."""
    from . import refresh
    store = open_store(args.dest, config.DATA_DIR)
    backbones = [b.strip() for b in args.backbones.split(",") if b.strip()] or None
    report = refresh.refresh(conn, store, scope=args.scope, size=args.size, backbones=backbones,
                             compare=not args.no_compare, lookup_taxonomy=not args.no_taxonomy,
                             taxonomy_minutes=args.taxonomy_minutes)
    print(json.dumps({"export": report.export, "fetch": report.fetch,
                      "taxonomy": report.taxonomy, "download": report.download,
                      "embedded": report.embedded}, indent=2))
    if report.comparison:
        from . import evaluate
        print_scoreboard(evaluate.scoreboard(conn, report.comparison["comparison_id"]))


def cmd_candidates(conn, args) -> None:
    """Records on .org that have a sequence but haven't been assessed yet."""
    from . import prospective
    print(f"{prospective.export_candidates(conn):,} candidates awaiting validation on .org")


def cmd_predict_pending(conn, args) -> None:
    """Identify not-yet-validated records now; check the answers when they turn green."""
    from . import models, prospective
    from .identify import Identifier
    name = models.storage_name(args.backbone)
    ids = prospective.unpredicted(conn, name, args.method, args.limit)
    print(f"{len(ids):,} candidates to predict with {name} / {args.method}")
    if not ids:
        return
    identifier = Identifier(conn, name, args.method)
    stats = prospective.predict_pending(conn, identifier, models.load_backbone(args.backbone),
                                        ids, prospective.PhotoFetcher())
    print(json.dumps(stats, indent=2))


def cmd_nightly(conn, args) -> None:
    """The nightly update (nightly.py): what it did, what tonight would change, or run it now.
    --plan only reads, so it also runs before the update is turned on (and on a laptop)."""
    from . import nightly, permissions
    settings = nightly.Settings.from_env()
    if args.plan:
        base_url, key = config.setting("MV_ORG_BASE_URL"), permissions.org_key()
        if not (base_url and key):
            raise SystemExit("set MV_ORG_BASE_URL and MV_ORG_VISION_KEY(_FILE)")
        rows, generated = nightly.fetch_green(base_url, key)
        plan = nightly.changes(conn, records.build_records(rows, generated))
        limit = settings.removal_limit(plan["before"])
        plan["removals_refused"] = plan["removed"] > limit
        plan["removal_limit"] = limit
        print(json.dumps(plan, indent=2))
        return
    if not (config.RELEASE_ROOT and nightly.enabled()):
        raise SystemExit("the nightly update runs on the server box: set MV_RELEASE_ROOT and "
                         "MV_NIGHTLY=1")
    layer = nightly.layer_for(config.RELEASE_ROOT)
    if args.now:
        if not layer.manifest.is_file():
            raise SystemExit("the server has not made this release's layer yet: start it first")
        if args.accept_removals:
            layer.accept_removals.touch()
        layer.run_now.touch()
        print("asked the server to run the nightly update within a minute"
              + (", taking the removals" if args.accept_removals else "")
              + "; `mv nightly` shows the result")
        return
    zone = None
    try:
        zone = settings.zone()
    except Exception as e:  # noqa: BLE001 - the report is still useful without it
        print(f"(time zone {settings.tz!r}: {e})", file=sys.stderr)
    print(json.dumps(nightly.status(conn, settings, zone=zone), indent=2))


def cmd_confused_with(conn, args) -> None:
    """mycomap.org's "misidentified as" table as the server reads it (confusions.py): its
    state, what a name gets, or --fetch to read .org now (the server picks it up within a
    minute). The cache sits beside the manifest the server serves."""
    from . import confusions, names, nightly
    cache = confusions.cache_path(nightly.served_manifest())
    if args.fetch:
        base_url = config.setting("MV_ORG_BASE_URL")
        if not base_url:
            raise SystemExit("set MV_ORG_BASE_URL")
        report = confusions.refresh(cache, lambda: confusions.fetch_all(base_url),
                                    labels=set(names.manifest_labels(conn).values()))
        print(json.dumps(report, indent=2))
        return
    if args.names:
        table = confusions.load(cache)
        if table is None:
            raise SystemExit(f"no table at {cache}: run `mv confused-with --fetch`")
        print(json.dumps({n: table.confused_with(n) for n in args.names}, indent=2,
                         ensure_ascii=False))
        return
    print(json.dumps({"cache": str(cache), **confusions.health(cache),
                      **{k: v for k, v in confusions.read_state(cache).items()
                         if k in ("last_attempt_at", "last_error")}}, indent=2))


def cmd_prospective(conn, args) -> None:
    from . import prospective
    print(json.dumps(prospective.report(conn), indent=2))


def cmd_scoreboard_export(conn, args) -> None:
    """One model's rows of a comparison as JSON, for mv scoreboard-import on another machine."""
    from . import scoreboard_io
    text = json.dumps(scoreboard_io.export_runs(conn, args.comparison, args.backbone), indent=1)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            f.write(text)
        print(f"wrote {args.out}", file=sys.stderr)
    else:
        print(text)


def cmd_benchmark_export(conn, args) -> None:
    """A held-out report's aggregates as JSON, for mv benchmark-import on the server box."""
    from pathlib import Path
    from . import benchmark_io
    comparison = getattr(args, "comparison", None)
    if bool(getattr(args, "report", None)) == bool(comparison):
        raise SystemExit("give --report (a held-out report) or --comparison (on a release)")
    if comparison:
        try:
            payload = benchmark_io.export_comparison(conn, comparison,
                                                     getattr(args, "split", "val"),
                                                     sealed=getattr(args, "sealed", False))
        except ValueError as e:
            raise SystemExit(f"not exported: {e}")
    else:
        path = Path(args.report)
        report = json.loads(path.read_text(encoding="utf-8"))
        payload = benchmark_io.export_summary(report, path.name, args.reproducibility)
    text = json.dumps(payload, indent=1)
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8")
        print(f"wrote {args.out}", file=sys.stderr)
    else:
        print(text)


def cmd_experiments_check(args) -> int:
    """Check every experiment entry against the registry's rules; exit 1 on any bad one.
    Run it in the private research checkout before committing an entry: the site skips a
    bad entry (and logs it) rather than failing the whole list."""
    from pathlib import Path
    from . import experiments
    directory = Path(args.dir) if args.dir else experiments.EXPERIMENTS_DIR
    if not directory.is_dir():
        print(f"no experiments folder at {directory}", file=sys.stderr)
        return 1
    found, problems = experiments.load_checked(directory)
    for name, why in problems:
        print(f"BAD {name}: {why}")
    print(f"{len(found)} entries ok, {len(problems)} bad ({directory})")
    return 1 if problems else 0


def cmd_benchmark_import(conn, args) -> None:
    """(server box) A benchmark export into the manifest the site serves; '-' reads stdin."""
    from . import benchmark_io
    text = sys.stdin.read() if args.file == "-" else open(args.file, encoding="utf-8").read()
    try:
        result = benchmark_io.import_summary(conn, json.loads(text))
    except (benchmark_io.ImportRefused, ValueError) as e:
        raise SystemExit(f"not imported: {e}")
    print(json.dumps(result, indent=2))


def cmd_scoreboard_import(conn, args) -> None:
    """Rows from mv scoreboard-export into this machine's scoreboard (on the server box: the
    manifest the site serves). `-` reads them from standard input."""
    from . import scoreboard_io
    if args.file == "-":
        text = sys.stdin.read()
    else:
        with open(args.file, encoding="utf-8") as f:
            text = f.read()
    try:
        result = scoreboard_io.import_runs(conn, json.loads(text))
    except (scoreboard_io.ImportRefused, ValueError) as e:
        raise SystemExit(f"not imported: {e}")
    print(json.dumps(result, indent=2))


def cmd_calibrate_sets(conn, args) -> None:
    """Fit likely sets (likely.py) into a comparison saved before they existed."""
    from . import evaluate
    done = evaluate.calibrate_sets(conn, args.comparison, args.backbone, args.method)
    for d in done:
        print(f"{d['backbone']} / {d['method']}")
        for rank, s in d["sets"].items():
            if not s:
                print(f"  {rank:8} no short enough set reaches 50%")
                continue
            check = s.get("crosscheck") or {}
            print(f"  {rank:8} target {s.get('target', s['coverage']):.0%} (asked "
                  f"{s['requested']:.0%}), floor {s['floor']:.4f}; on held-back halves "
                  f"(the coverage stated): {check.get('coverage')}, mean size "
                  f"{check.get('mean_size')}; "
                  f"true names no list could hold: {s['unlistable_share']:.1%} of {s['n']:,}")


def cmd_scoreboard(conn, args) -> None:
    from . import evaluate
    print_scoreboard(evaluate.scoreboard(conn, args.comparison))


def cmd_models(conn, args) -> None:
    from . import embed, evaluate, models
    conn.executescript(embed.SCHEMA)
    counts = dict(conn.execute("select backbone, count(*) from embeddings group by 1").fetchall())
    print("Backbones (use an alias, or any timm:<name> / open_clip:<name>):")
    for name, alias in models.ALIASES.items():
        print(f"  {name:<14} {counts.pop(name, 0):>9,} photos embedded  {alias.note}")
        print(f"  {'':<14} {alias.spec}")
    for name, n in counts.items():
        print(f"  {name:<14} {n:>9,} photos embedded")
    print("Methods: " + ", ".join(evaluate.METHODS))


def cmd_trees(conn, args) -> None:
    from pathlib import Path

    import numpy as np
    from PIL import Image

    from . import trees
    if args.action == "build":
        print(f"{trees.build()} written")
        return
    identifier = trees.TreeIdentifier.load()
    if args.action == "show":
        print(f"{len(identifier.trees)} trees, {len(identifier.others)} other names compared "
              f"beside them, {len(identifier.regions)} states and provinces")
        return
    if not args.photos:
        raise SystemExit("identify needs photos of one tree")
    from .models import load_backbone
    model = load_backbone(trees.BASE)
    vectors = [model.encode([Image.open(Path(p)).convert("RGB")]) for p in args.photos]
    print(json.dumps(identifier.identify(np.concatenate(vectors), args.region), indent=2,
                     ensure_ascii=False))


def cmd_life(conn, args) -> None:
    from pathlib import Path

    from . import life
    if args.action == "build":
        if not args.measured:
            raise SystemExit("build needs --measured, the ecology-names folder")
        print(life.build(Path(args.measured), Path(args.folder), args.list))
        return
    if args.action == "places" and bool(args.boundaries) == bool(args.from_records):
        raise SystemExit("places needs --boundaries FILE [FILE ...] (the US county and "
                         "Canadian census-division files, docs/life.md), or --from-records")
    identifier = life.LifeIdentifier.load(Path(args.folder))
    if args.action == "places":
        # The website's state or province for a place (site_life.py). From boundary files
        # (US Census counties, StatCan census divisions); --from-records keeps the old grid
        # from the reference records' own states, which misplaces states with few records.
        from . import site_life
        if args.boundaries:
            features, sources = site_life.read_boundaries(args.boundaries)
            skipped = sorted({str(f["stateCode"]) for f in features} - set(identifier.regions))
            places = site_life.build_places_from_boundaries(features, identifier.regions,
                                                            sources=sources)
            for line in sources:
                print(f"from {line}")
            if skipped:
                print(f"skipped (not in the list's states and provinces): {', '.join(skipped)}")
        else:
            points = conn.execute(
                "SELECT latitude, longitude, state FROM records WHERE latitude IS NOT NULL "
                "AND longitude IS NOT NULL AND state IS NOT NULL AND country IN ('US', 'CA')")
            places = site_life.build_places(points, identifier.regions)
        places.save(Path(args.folder) / site_life.PLACES)
        print(f"{site_life.PLACES}: {int((places.grid > 0).sum()):,} cells of "
              f"{places.grid.size:,} have a state or province ({places.step} degree cells)")
        return
    print({**identifier.card, "states and provinces": len(identifier.regions)})


def cmd_fungus_gate(conn, args) -> None:
    from datetime import datetime, timezone
    from pathlib import Path

    from . import fungusgate
    if args.action in ("embed", "tune"):
        from . import fungusgate_tune as tune
        if not args.out:
            raise SystemExit("--out is required")
        if args.action == "embed":
            if not args.list:
                raise SystemExit("embed needs --list (key<TAB>path per line)")
            n = tune.embed_list(args.backbone, Path(args.list), Path(args.out))
            print(f"{n} photos embedded into {args.out}")
            return
        rel = _dataset_release(args)
        if rel is not None:
            # Paper E10: re-tuned on a release (val decides), Open Images negatives only.
            missing = [o for o in ("dev", "ood", "ood_manifest", "negatives")
                       if not getattr(args, o)]
            if missing:
                raise SystemExit("tune --release needs " + ", ".join(
                    "--" + m.replace("_", "-") for m in missing))
            if not 0.0 <= args.max_lost_share < 1.0:
                raise SystemExit("--max-lost-share is a share of DEV records, 0 <= x < 1")
            from .embed import load_embeddings
            base = args.on_served or args.frozen_base
            report = tune.tune_release(rel, Path(args.dev), Path(args.ood),
                                       Path(args.ood_manifest), Path(args.negatives),
                                       Path(args.out), load_embeddings(conn, base),
                                       Path(args.text_from) if args.text_from else None,
                                       args.on_served, max_lost_share=args.max_lost_share,
                                       base=args.frozen_base)
            print(json.dumps(report["chosen"], indent=2))
            print(f"gate and report.json in {args.out}")
            return
        missing = [o for o in ("dev", "ood", "ood_manifest", "exclude") if not getattr(args, o)]
        if missing:
            raise SystemExit("tune needs " + ", ".join("--" + m.replace("_", "-") for m in missing))
        report = tune.tune(conn, Path(args.dev), Path(args.ood), Path(args.ood_manifest),
                           Path(args.exclude), Path(args.out), args.benchmark,
                           Path(args.negatives) if args.negatives else None,
                           Path(args.embeddings_root) if args.embeddings_root else None,
                           Path(args.text_from) if args.text_from else None,
                           args.on_served, base=args.frozen_base)
        print(json.dumps(report["chosen"], indent=2))
        print(f"gate and report.json in {args.out}; copy the gate into data/models to serve it")
        return
    if args.action == "show":
        gate = fungusgate.FungusGate.load()
        if gate is None:
            print("No fungus gate saved: identifications run ungated.")
            return
        t = gate.thresholds
        print(f"Fungus gate ({gate.mode}) on {gate.base} vectors: not a fungus below p={t.not_fungus}, "
              f"not sure below p={t.unsure}; {len(gate.classes)} prompts in "
              f"{len(set(gate.classes.tolist()))} classes")
        print(json.dumps(gate.provenance, indent=2))
        return
    if not 0 <= args.not_fungus <= args.unsure <= 1:
        raise SystemExit("need 0 <= --not-fungus <= --unsure <= 1")
    probe = None
    if args.probe:
        import numpy as np
        with np.load(args.probe) as f:
            probe = (f["w"], float(f["b"]))
    gate = fungusgate.build(fungusgate.Thresholds(args.not_fungus, args.unsure),
                            provenance={"tuned_on": args.tuned_on, "note": args.note,
                                        "built_at": datetime.now(timezone.utc).isoformat()},
                            probe=probe, mode=args.mode)
    print(f"saved {gate.save()}")


def cmd_photo_tagger(conn, args) -> None:
    """The photo-type tagger served on Identify (phototypes.py): build its file from the
    research output (a pinned model and the bands it was seeded with), or show one."""
    from datetime import datetime, timezone
    from pathlib import Path

    from . import config, phototypes
    if args.action == "build":
        if not (args.model and args.bands):
            raise SystemExit("build needs --model (a pinned research model.npz: PT_OUT/t20 for "
                             "the bioclip-2-336 gate, PT_OUT/t10 for bioclip-2) and --bands "
                             "(its bands: PT_OUT/t21_336_bands.json, PT_OUT/t13_v2_seed.json)")
        try:
            tagger = phototypes.build(Path(args.model), Path(args.bands),
                                      built_at=datetime.now(timezone.utc).isoformat(
                                          timespec="seconds"))
        except phototypes.Refused as e:
            raise SystemExit(f"refused: {e}") from None
        out = Path(args.out) if args.out else config.DATA_DIR / "models" / f"{phototypes.NAME}.npz"
        tagger.save(out)
        print(f"saved {out} and {phototypes.sidecar(out).name} (tagger {tagger.version}, "
              f"fingerprint {tagger.fingerprint()}, sha256 {phototypes.sha256_file(out)})")
        print(f"serve it with {phototypes.SETTING}={out}")
        return
    named = args.out or config.setting(phototypes.SETTING)
    if not named:
        print(f"No photo-type tagger: {phototypes.SETTING} is unset, so photos are not tagged.")
        return
    try:
        tagger = phototypes.PhotoTagger.load(Path(named))
    except phototypes.Refused as e:
        raise SystemExit(f"{named} would be refused: {e}") from None
    print(json.dumps({**tagger.summary(), "bands": tagger.bands, "floor": tagger.floor,
                      "provenance": tagger.provenance}, indent=2))


def cmd_serve(conn, args) -> None:
    from .api import serve
    conn.close()
    serve(args.host, args.port)


def cmd_fetch_place_fallback(conn, args) -> None:
    """Placeless records' region from their own source (placefallback.py): iNat place_ids,
    MO location names (mopoints reads every MO record's point and name first)."""
    from . import mopoints, placefallback
    out = placefallback.fetch_inat(conn)
    out["mo_points"] = mopoints.fetch_all(conn)
    out.update(placefallback.decide_mo(conn))
    out["records_marked_north_america"] = placefallback.apply(conn)
    print(json.dumps(out, indent=2))


def cmd_fetch_mo_points(conn, args) -> None:
    """MO records' public points (mopoints.py), read anonymously at MO's pace."""
    from . import mopoints
    print(json.dumps(mopoints.fetch_all(conn, refresh=args.refresh, limit=args.limit),
                     indent=2))


def cmd_twins(conn, args) -> None:
    """The cross-post twin table the server leaves out with a linked observation (twins.py),
    from a dHash index of the photos, written beside the manifest (`mv release` ships it)."""
    import numpy as np

    from . import twins
    links = []
    if args.links:
        with open(args.links, newline="", encoding="utf-8") as f:
            links = [(r["inat"], r["mo"]) for r in csv.DictReader(f, delimiter="	")]
    with np.load(Path(args.dhash_index), allow_pickle=False) as z:
        index_meta = json.loads(str(z["meta"]))
        table = twins.build(conn, z["photo_key"], z["dhash"], links=links, source_note={
            "dhash_release": index_meta.get("release"),
            "dhash_algorithm": index_meta.get("algorithm")})
    out = Path(args.out) if args.out else config.DATA_DIR / twins.FILE
    twins.save(table, out)
    print(json.dumps({"file": str(out), **table["meta"]}, indent=2))


def cmd_release(conn, args) -> None:
    from . import release
    print(json.dumps(release.publish(conn, _split(args.backbones), label=args.label,
                                     make_current=args.make_current,
                                     int8_vectors=args.int8_vectors,
                                     twin_groups_file=args.twin_groups), indent=2))


def cmd_pull_release(conn, args) -> None:
    from . import release
    if not config.RELEASE_ROOT:
        raise SystemExit("pull-release runs on the server box: set MV_RELEASE_ROOT")
    print(json.dumps(release.pull(config.RELEASE_ROOT, args.release, keep=args.keep), indent=2))


def shown(name: str) -> str:
    """A name with what can't be seen made visible (a non-breaking space, a character
    that was lost on the way), as Python would write it."""
    return "".join(c if c.isprintable() and ord(c) != 0xFFFD
                   else c.encode("unicode_escape").decode() for c in name)


def cmd_name_spellings(conn, args) -> None:
    """Names written more than one way: which Vision merges, which wait for a person."""
    from . import names
    if hasattr(sys.stdout, "reconfigure"):      # a console that can't print a curly quote
        sys.stdout.reconfigure(errors="backslashreplace")
    rows = names.name_counts(conn)
    groups = names.group_name_variants(rows)
    report = names.summary(rows, groups)
    if args.json:
        print(json.dumps({"summary": report, "groups": [g.as_dict() for g in groups]},
                         indent=2))
        return
    merged, left = report["merged_in_vision"], report["left_for_a_person"]
    print(f"{report['names']:,} names in the manifest are {report['labels']:,} labels in Vision")
    print(f"{report['groups']:,} names need a fix on mycomap.org "
          f"({report['records_to_fix']:,} records)")
    print(f"  merged in Vision (only the writing differs): {merged['groups']:,} names, "
          f"{merged['spellings']:,} spellings, {merged['records']:,} records "
          f"({merged['records_relabelled']:,} re-labelled)")
    print(f"  left for a person, kept as separate labels: {left['groups']:,} names, "
          f"{left['spellings']:,} spellings, {left['records']:,} records")
    for g in groups:
        if g.confidence != "check":
            continue
        proposed = f"proposed: {g.proposed_name}" if g.proposed_name else "a person chooses"
        print()
        print(f"{shown(g.key)}  [{', '.join(g.reasons)}]  {proposed}")
        for s in g.spellings:
            print(f"  {s.records:>7,}  {shown(s.name)}")


def cmd_fetch_taxonomy(conn, args) -> None:
    """Family, order, class and phylum per genus from iNat (1 request/s, resumable)."""
    from . import taxonomy
    print("Asking iNat about each genus the records use (read-only, 1 request/s)...")
    print(json.dumps(taxonomy.fetch(conn, refresh=args.refresh,
                                    older_than_days=args.older_than, limit=args.limit),
                     indent=2))
    print(json.dumps(taxonomy.report(conn), indent=2))


def cmd_taxonomy(conn, args) -> None:
    """What the iNat taxonomy changes, and the genera a person should look at."""
    from . import taxonomy
    print(json.dumps(taxonomy.report(conn), indent=2))


def cmd_guests(conn, args) -> None:
    """Records whose DNA name is a guest of the fungus in the photo (guests.py)."""
    from . import guests, names, taxonomy
    labels = names.manifest_labels(conn)
    tax = taxonomy.for_manifest(conn)
    counts: dict[tuple[str, str], int] = {}
    for name, genus, family in conn.execute("select scientific_name, genus, family from records"):
        label = (labels.get(name, name) or "").strip()
        lab = taxonomy.labels_for(label, genus, family, label != (name or "").strip(), tax)
        group = guests.group_of(lab.genus)
        if group:
            counts[(group, lab.genus)] = counts.get((group, lab.genus), 0) + 1
    out = {}
    for group in guests.GROUPS:
        rows = sorted(((g, n) for (gr, g), n in counts.items() if gr == group), key=lambda r: -r[1])
        out[group] = {"left out": bool(guests.excluded(next(iter(guests.GROUPS[group])))),
                      "records": sum(n for _, n in rows), "genera": dict(rows)}
    print(json.dumps(out, indent=2))


def cmd_status(conn, args) -> None:
    print(json.dumps(status_report(conn), indent=2))


def cmd_permissions(conn, args) -> None:
    """Photographers' answers from mycomap.org: pull them now, and/or show where they stand."""
    from . import permissions
    if args.sync:
        try:
            print(json.dumps(permissions.sync(conn, accept_shrink=args.accept_shrink), indent=2))
        except permissions.PermissionSyncError as e:
            print(f"sync failed: {e}", file=sys.stderr)
            sys.exit(1)
    print(json.dumps(permissions.status_report(conn), indent=2))


def cmd_refresh_licenses(conn, args) -> None:
    print(f"Re-reading iNat licences for records last checked over {args.older_than_hours} h ago "
          "(1 request/s)...")
    print(json.dumps(inat.refresh_licenses(conn, older_than_hours=args.older_than_hours,
                                           limit=args.limit), indent=2))


CONTRIBUTORS_SQL = """
select p.owner_login, max(p.owner_name) as owner_name, p.owner_user_id,
       count(*) as photos,
       sum(p.license_class = 'arr') as arr_photos,
       sum(p.license_class = 'nc') as nc_photos,
       sum(p.license_class = 'open') as open_photos,
       count(distinct op.observation_id) as records
from photos p
join observation_photos op on op.photo_id = p.photo_id
join records r on r.observation_id = op.observation_id
group by p.owner_login, p.owner_user_id
order by arr_photos desc, photos desc
"""


def cmd_contributors(conn, args) -> None:
    """Who took the training photos, with an all-rights-reserved count for permission requests."""
    config.ensure_dirs()
    rows = conn.execute(CONTRIBUTORS_SQL).fetchall()
    if args.arr_only:
        rows = [r for r in rows if r["arr_photos"]]
    path = config.REPORTS_DIR / ("contributors-arr.csv" if args.arr_only else "contributors.csv")
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(rows[0].keys() if rows else [])
        for r in rows:
            w.writerow(list(r))
    print(f"{len(rows):,} contributors -> {path}")


def cmd_feedback(conn, args) -> None:
    """The Human Feedback queue (feedback.py): seed it from review lists, or show its counts."""
    from pathlib import Path

    from . import feedback
    if args.action == "slip-crops":                       # reads a copy; opens no Store
        _slip_crops(conn, args)
        return
    if args.action == "logo-crops":                       # reads the manifest; opens no Store
        from . import logo_crops
        rows, counts = logo_crops.find(conn, args.backbone, Path(args.embeddings),
                                       logo_crops.read_list(args.known), args.threshold)
        logo_crops.write_list(rows, args.out)
        print(json.dumps({"out": args.out, "rows": len(rows), **counts}, indent=2))
        return
    if args.action in ("export-photo-exclusions", "export-photo-crops"):   # a copy; no Store
        from . import feedback_export
        key = Path(args.key_file).read_bytes().strip()
        run = feedback_export.export_crops
        if args.action == "export-photo-exclusions":
            # The mode has no default (the paper coordinator's ruling of 15 Nov 2026); the
            # held records' list is the seal gate's (MV_FEEDBACK_HOLD_KEYS) unless named.
            run = functools.partial(
                feedback_export.export, mode=args.mode,
                v1_test_release=Path(args.v1_test_release),
                hold_keys=args.hold_keys or config.setting("MV_FEEDBACK_HOLD_KEYS"),
                hold_sha256=args.hold_sha256 or config.setting("MV_FEEDBACK_HOLD_SHA256"),
                expect_v1_test_sha256=args.expect_v1_test_sha256)
        try:
            data, summary = run(Path(args.store_copy), Path(args.release), args.as_of, key,
                                feedback.default_path(), args.expect_key_fingerprint)
        except feedback_export.ExportError as e:
            raise SystemExit(f"export refused: {e}") from None
        Path(args.out).write_bytes(data)
        Path(args.out).with_suffix(".summary.json").write_text(
            json.dumps(summary, indent=1) + "\n", encoding="utf-8")
        print(json.dumps({"out": args.out, **summary}, indent=2))
        return
    path = Path(args.store) if args.store else feedback.default_path()
    store = feedback.Store(path)
    if args.action == "seal-check":
        gate = feedback.SealGate.from_manifest(conn, v1_keys_path=args.v1_keys,
                                               hold_keys_path=args.hold_keys,
                                               hold_sha256=args.hold_sha256)
        out = feedback.seal_check(store, gate)
        print(json.dumps({"store": str(path), **out}, indent=2))
        if not out["ok"]:
            raise SystemExit(1)
        return
    if args.action == "load-audit-scores":
        print(json.dumps({"store": str(path), **_load_audit_scores(conn, store, args)}, indent=2))
        return
    if args.action == "seed":
        out = feedback.seed_files(store, conn, Path(args.queue) if args.queue else None,
                                  Path(args.crosswalk) if args.crosswalk else None,
                                  Path(args.hits) if args.hits else None,
                                  blind_ratio=args.blind_ratio, seed=args.seed,
                                  twin_locations=Path(args.twin_locations)
                                  if args.twin_locations else None,
                                  answer_key_groups=Path(args.answer_key_groups)
                                  if args.answer_key_groups else None,
                                  slip_crops=Path(args.slip_crops) if args.slip_crops else None,
                                  priority=Path(args.priority) if args.priority else None,
                                  logo_crops=Path(args.logo_crops) if args.logo_crops else None)
        print(json.dumps({"store": str(path), "seeds": out}, indent=2))
    elif args.action == "seed-nightly-tags":
        print(json.dumps({"store": str(path), **_seed_nightly_tags(conn, store, args)}, indent=2))
    else:
        print(json.dumps({"store": str(path), "types": store.summary()}, indent=2))


def _load_audit_scores(conn, store, args) -> dict:
    """`mv feedback load-audit-scores`: the rescoring audit's out-of-fold tagger scores
    (photo_audit.py), checked against the store, the paper's seal and the hold list; the queue's
    items and decisions are never changed. The dry run writes nothing."""
    import getpass
    from pathlib import Path

    from . import feedback, photo_audit
    gate = feedback.SealGate.from_manifest(conn, v1_keys_path=args.v1_keys,
                                           hold_keys_path=args.hold_keys,
                                           hold_sha256=args.hold_sha256)
    try:
        test_keys = (photo_audit.read_key_list(args.v1_test_keys, args.v1_test_sha256)
                     if args.v1_test_keys else None)
        return photo_audit.load(store, Path(args.tsv), args.expect_sha256, gate,
                                Path(args.manifest) if args.manifest else None, test_keys,
                                only_v1=args.only_v1, dry_run=args.dry_run,
                                loaded_by=getpass.getuser())
    except photo_audit.LoadRefused as e:
        raise SystemExit(f"load refused: {e}") from None


def _seed_nightly_tags(conn, store, args) -> dict:
    """`mv feedback seed-nightly-tags`: the nightly photo review's catch-up
    (nightly_review.catch_up), through the box's seal gate. The dry run changes nothing."""
    from datetime import date

    from . import feedback, nightly, nightly_review, phototypes
    try:
        date.fromisoformat(args.since)
    except ValueError:
        raise SystemExit(f"--since is a day, YYYY-MM-DD, not {args.since!r}") from None
    try:
        tagger = phototypes.PhotoTagger.from_setting()
    except phototypes.Refused as e:
        raise SystemExit(f"the photo-type tagger can't be served: {e}") from None
    if tagger is None:
        raise SystemExit("set MV_PHOTO_TAGGER to the served photo-type tagger")
    try:
        bands = (tuple(_split(args.bands)) if args.bands else nightly_review.bands_from_env())
        if set(bands) - set(phototypes.BANDS):
            raise ValueError(f"--bands names {', '.join(phototypes.BANDS)}")
    except ValueError as e:
        raise SystemExit(str(e)) from None
    conn.execute("pragma busy_timeout = 30000")      # the server writes the layer too
    store.gate = feedback.SealGate.from_manifest(conn)
    layer = (nightly.layer_for(config.RELEASE_ROOT)
             if nightly.enabled() and config.RELEASE_ROOT else None)

    def load_model():
        import torch

        from . import models
        if args.threads:
            torch.set_num_threads(args.threads)
        return models.load_backbone(tagger.base)
    return nightly_review.catch_up(
        conn, store, tagger, args.since, bands=bands, dry_run=args.dry_run, limit=args.limit,
        load_model=load_model, work_dir=(layer.root / "review-photos") if layer else None,
        busy=(lambda: layer.lock.exists()) if layer else None,
        log=lambda s: print(s, file=sys.stderr))


def _slip_crops(conn, args) -> None:
    """`mv feedback slip-crops`: the specimen detector (slipcrop.py) on every photo a person
    leaves out as a field slip in a store COPY, in the tranches asked for, appending the seed
    file `mv feedback seed --slip-crops` reads. Photos come from this machine's copies, else
    their source (photo_review.ReviewPhotos: the same hosts and pacing as the review pages)."""
    from pathlib import Path

    from . import feedback, feedback_export
    from . import photo_review as pr
    from . import recovered_labels as rl
    from . import slipcrop
    from .embed import decode
    tranches = set(_split(args.tranche))
    unknown = tranches - set(rl.TRANCHE_CODES)
    if unknown:
        raise SystemExit(f"unknown tranche(s) {sorted(unknown)}: {', '.join(rl.TRANCHE_CODES)}")
    try:
        copy = feedback_export._open_copy(Path(args.store_copy), feedback.default_path())
    except feedback_export.ExportError as e:
        raise SystemExit(f"slip-crops refused: {e}") from None
    picks = [p for p in rl.slip_photos_in_copy(copy) if p["tranche"] in tranches]
    copy.close()
    if args.photos:                     # only these photos (e.g. the priority list's)
        wanted = rl.read_photo_keys(Path(args.photos))
        picks = [p for p in picks if p["photo_key"] in wanted]
    # Only v1 train or val photos, never a v1-test record before the unseal; the paper's seal
    # is asserted on each photo as well (recovered_labels.v1_check).
    import sqlite3
    rel = sqlite3.connect(f"file:{Path(args.release).as_posix()}?mode=ro", uri=True)
    splits = dict(rel.execute("select record_key, split from records"))
    rel.close()
    seal = feedback.SealGate.from_manifest(conn)
    check = rl.v1_check(splits, seal)
    picks, refused = rl.job_photos(picks, check)
    if refused:
        print(f"slip-crops: refused {refused}", file=sys.stderr)
    photos = pr.ReviewPhotos(lambda sql, params: conn.execute(sql, params).fetchall(),
                             permission_view=lambda: None)

    def image(p):
        """The photo as embedding reads it (embed.decode: EXIF orientation applied), so a box
        means the same pixels there: this machine's largest copy, else the source's large."""
        from .licenses import photo_url
        row = photos.one(p["photo_key"])
        if row is None:
            return None
        rank = {"original": 0, "large": 1, "medium": 2, "small": 3}
        for store, size, path in sorted(conn.execute(
                "select store, size, path from photo_copies where photo_id = ?",
                (row.photo_id,)).fetchall(), key=lambda c: rank.get(c[1], 9)):
            try:
                return decode(photos.read(store, path))
            except Exception:                    # noqa: BLE001 - a missing copy: try the next
                continue
        try:
            data = photos.source.get(photo_url(row.source, row.source_url, "large"), row.source)
            return decode(data) if data else None
        except Exception:                        # noqa: BLE001 - no usable URL, not an image
            return None
    if args.device == "cuda" and args.gpu_memory_gb:
        import torch
        total = torch.cuda.get_device_properties(0).total_memory
        torch.cuda.set_per_process_memory_fraction(min(1.0, args.gpu_memory_gb * 2**30 / total))
    detector = slipcrop.Detector(device=args.device, threads=args.threads, grow=args.grow)
    print(f"slip-crops: {len(picks):,} slip photos in {sorted(tranches)}", file=sys.stderr)
    out = rl.run_slip_crops(picks, image, detector.detect, Path(args.out), check,
                            limit=args.limit, log=lambda s: print(s, file=sys.stderr))
    print(json.dumps({"out": args.out, "tranches": sorted(tranches), "refused": refused, **out},
                     indent=2))


def cmd_holdout(conn, args) -> None:
    """Records no training, reference index, release or nightly update may take (holdouts.py)."""
    from pathlib import Path

    from . import holdouts
    if args.action == "add":
        print(json.dumps(holdouts.add(conn, args.benchmark, holdouts.read_ids_csv(Path(args.csv))),
                         indent=2))
    elif args.action == "release":
        print(json.dumps(holdouts.release(conn, args.benchmark), indent=2))
    else:
        print(json.dumps(holdouts.summary(conn), indent=2))


def _heldout_ids(conn, args) -> list[str]:
    from pathlib import Path

    from . import heldout, holdouts
    subset = holdouts.read_ids_csv(Path(args.subset)) if getattr(args, "subset", None) else None
    return heldout.benchmark_ids(conn, args.name, subset, getattr(args, "limit", None),
                                 split=getattr(args, "split", None))


def cmd_heldout(conn, args) -> None:
    """The frozen held-out benchmark (heldout.py, heldout_report.py)."""
    from pathlib import Path

    from . import heldout
    if args.action == "freeze":
        if bool(args.dev) != bool(args.test):
            raise SystemExit("give both --dev and --test, or neither")
        out = heldout.freeze(conn, args.name, Path(args.csv),
                             titles_tsv=Path(args.titles) if args.titles else None,
                             links_csv=Path(args.links) if args.links else None,
                             snapshot_csv=Path(args.snapshot) if args.snapshot else None,
                             expect_sha=args.expect_sha,
                             splits={"dev": Path(args.dev), "test": Path(args.test)}
                             if args.dev else None,
                             split_json=Path(args.split_json) if args.split_json else None,
                             holdout=args.holdout, force=args.force)
        print(json.dumps(out, indent=2))
    elif args.action == "fetch":
        ids = _heldout_ids(conn, args)
        print(f"iNat details for {len(ids):,} records of {args.name} (1 request/s)...")
        out = {"details": heldout.fetch_details(conn, args.name, ids, refresh=args.refresh)}
        if not args.details_only:
            store = open_store(args.dest, heldout.bench_dir(conn, args.name))
            out["photos"] = heldout.fetch_photos(
                conn, args.name, ids, store, size=args.size, max_hours=args.max_hours,
                policies=photos.default_policies(args.static_day_gb))
            out["photos"]["gb"] = round(out["photos"]["bytes"] / photos.GB, 2)
        print(json.dumps(out, indent=2))
    elif args.action == "predict":
        from . import models
        ids = _heldout_ids(conn, args)
        name = models.storage_name(args.backbone)
        models.resolve_spec(args.backbone)          # fail early on an unknown backbone
        out = heldout.predict(conn, args.name, name, _split(args.methods), ids,
                              lambda: models.load_backbone(args.backbone), place=args.place,
                              size=args.size, batch_size=args.batch_size, redo=args.redo,
                              scores_out=Path(args.scores_out) if args.scores_out else None,
                              release=_dataset_release(args))
        print(json.dumps(out, indent=2))
    elif args.action == "inat":
        from . import inat_cv
        ids = _heldout_ids(conn, args)
        cache = Path(args.cache) if args.cache else config.DATA_DIR / "inat_cv_cache"
        client = inat_cv.InatClient(inat_cv.read_jwt(), cache)
        print(f"iNat computer vision on {len(ids):,} records of {args.name} (1 request/s)...")
        print(json.dumps(heldout.inat_cv(conn, args.name, ids, client, size=args.size,
                                         redo=args.redo), indent=2))
    elif args.action == "import-external":
        print(json.dumps(heldout.import_external(conn, args.name, Path(args.results),
                                                 args.backbone, redo=args.redo,
                                                 release=_dataset_release(args)), indent=2))
    else:
        from . import heldout_report, holdouts
        subset = holdouts.read_ids_csv(Path(args.subset)) if args.subset else None
        out = heldout_report.report(conn, args.name, split=args.split, subset=subset,
                                    reference_backbone=args.reference_backbone,
                                    reference_hash=args.reference_hash,
                                    log=lambda s: print(s, file=sys.stderr))
        print_heldout_report(out)


def cmd_calibration(args) -> int:
    """mv calibration copy (calcopy.py): another model's calibration as the target's rows."""
    from pathlib import Path

    from . import calcopy, nightly
    if args.source == args.target:
        print("refused: --from and --to are the same model")
        return 2
    path = Path(args.manifest) if args.manifest else nightly.served_manifest()
    if not path.is_file():
        print(f"refused: no manifest at {path}")
        return 2
    ro = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)
    methods = ({m.strip() for m in args.methods.split(",") if m.strip()}
               if args.methods else None)
    try:
        if args.from_file:
            planned, skipped = calcopy.plan_from_file(Path(args.from_file), args.source), []
            if methods:
                planned = [p for p in planned if p.method in methods]
        else:
            src_path = Path(args.from_manifest) if args.from_manifest else path
            src = (ro if src_path == path else
                   sqlite3.connect(src_path.resolve().as_uri() + "?mode=ro", uri=True))
            planned, skipped = calcopy.plan_from_rows(src, args.source, methods)
        rows = calcopy.rows_to_write(args.target, planned, args.note, by=args.by)
        clash = calcopy.clashes(ro, args.target, planned)
        print(f"manifest: {path}")
        print(f"{len(rows)} row(s) for {args.target}, copied from {args.source}"
              + (f" ({Path(args.from_file).name})" if args.from_file else "") + ":")
        for line in calcopy.describe(planned, rows):
            print(line)
        for line in skipped:
            print(f"  skipped: {line}")
        served = config.setting("MV_DEFAULT_METHOD")         # what the server answers with
        shown = calcopy.methods_reading(planned)
        if served and served not in shown and served in calcopy.evaluate.METHODS:
            shown.append(served)
        reads = calcopy.served_reads(ro, args.target, rows, shown)
        print("what serving would read for the target afterwards (this environment's "
              f"MV_PLACE_CALIBRATION={config.setting('MV_PLACE_CALIBRATION') or 'shared'}, "
              f"MV_PLACE_SETTING={config.setting('MV_PLACE_SETTING') or 'default'}):")
        for m, got in reads.items():
            print(f"  {m}: {json.dumps(got, sort_keys=True)}")
        if served in reads and reads[served] is None:
            print(f"warning: the served method (MV_DEFAULT_METHOD={served}) would still read "
                  "no calibration for the target")
        if not rows:
            print("refused: nothing to copy")
            return 2
        if clash and not args.replace:
            print("refused: the target already has rows for these methods (add --replace to "
                  "add the copies as newer rows; nothing is deleted):")
            for c in clash:
                print(f"  {c}")
            return 2
    except calcopy.Refused as e:
        print(f"refused: {e}")
        return 2
    finally:
        ro.close()
    if args.dry_run:
        print("dry run: nothing written")
        return 0
    rw = sqlite3.connect(path, timeout=30, isolation_level=None)
    try:
        rw.execute("pragma busy_timeout = 30000")
        ids = calcopy.insert(rw, rows, check=None if args.replace else (
            lambda c: calcopy.clashes(c, args.target, planned)))
    except calcopy.Refused as e:
        print(f"refused: {e}")
        return 2
    finally:
        rw.close()
    print(f"written: eval_runs ids {', '.join(map(str, ids))}")
    return 0


def cmd_v1_test_count(args) -> None:
    """The sealed test's size so far, by the day each record turned green (v1_test_count.py):
    counts only, from the manifest opened read-only."""
    from pathlib import Path

    from . import dataset_release as dr
    from . import prospective, v1_test_count
    path = Path(args.manifest) if args.manifest else config.MANIFEST_PATH
    conn = v1_test_count.open_manifest(path)
    base = None
    if not args.no_base:
        try:
            base = dr.load_release(args.base, check_files=not args.no_check)
        except dr.ReleaseError as e:
            raise SystemExit(f"{e}; give --no-base to count by the seal rule alone")
    rrev, rph, _ = dr.read_review_lists([Path(f) for f in args.review or []])
    seal = args.seal or prospective.seal_time() or prospective.SEAL_DEFAULT
    countries = [c.strip().upper() for c in args.countries.split(",") if c.strip()]
    rep = v1_test_count.count(conn, seal=seal, countries=countries, base=base,
                              review_records=rrev, review_photos=rph,
                              strict_originals=args.strict_originals)
    rep["manifest"] = str(path)
    print(json.dumps(rep, indent=1) if args.json else v1_test_count.format_count(rep))


def cmd_paper_attrs(conn, args) -> None:
    """Per-find attributes for paper-score's slices and the place band (paper_attrs.py):
    data, not model output, from public points and dates only."""
    from pathlib import Path

    from . import paper_attrs
    from .dataset_release import load_release
    base = _dataset_release(args)
    if base is None:
        raise SystemExit("paper-attrs needs --release <id>")
    test = "val" if args.test == "val" else load_release(args.test, allow_draft=args.allow_draft)
    regions, eco = None, None
    if args.ecoregions:
        from . import ecoregions
        regions = ecoregions.Regions.load(Path(args.ecoregions))
        eco = {"file": args.ecoregions,
               "sha256": paper_attrs.sha256_file(Path(args.ecoregions)),
               "dbf_sha256": paper_attrs.sha256_file(Path(args.ecoregions).with_suffix(".dbf"))}
    attrs = paper_attrs.for_release(base, test, regions)
    vocab = None
    if args.vocab:
        # E15's same-vocabulary finds: <column>=<published model short name>.
        column, short = args.vocab.split("=", 1)
        classes = paper_attrs.model_classes(conn, short)
        credited = (paper_attrs.credited_pairs(Path(args.vocab_review))
                    if args.vocab_review else set())
        from .paper_score import scored_and_reference
        scored_rel, split, _r, _s = scored_and_reference(base, test)
        species = {str(r["record_key"]): r["species"] or "" for r in scored_rel.records(split)}
        for k, a in attrs.items():
            a[column] = "yes" if paper_attrs.in_vocabulary(species.get(k, ""), classes,
                                                           credited) else "no"
        vocab = {"column": column, "model": short, "classes": len(classes),
                 "review": args.vocab_review,
                 "review_sha256": paper_attrs.sha256_file(Path(args.vocab_review))
                 if args.vocab_review else None}
    secondary = None
    if args.e31_snapshot or args.mo_created:
        # E14's secondary rows (Steve, 27 Oct): created_at, inat_observation and RG as of
        # iNat CV's training export.
        from collections import Counter

        from .paper_score import scored_and_reference
        scored_rel, split, _r, _s = scored_and_reference(base, test)
        scored = [dict(r) for r in scored_rel.records(split)]
        inat_created, snap = {}, None
        secondary = {"rg_rule": "rg_by_identifications: each identifier's latest ID before the "
                                "date; a taxon at species or finer with >2/3 agreement and "
                                ">=2 agreeing IDs (no data-quality votes)",
                     "rg_as_of": args.rg_as_of}
        if args.e31_snapshot:
            from .expert_ids import CREATED_FILE, read_snapshot
            snap_path = Path(args.e31_snapshot)
            created_path = snap_path.with_name(CREATED_FILE)
            inat_created, key_of = paper_attrs.read_created_tsv(created_path)
            if args.rg_as_of:
                snap = {key_of[str(r["observation_id"])]: r for r in read_snapshot(snap_path)
                        if str(r["observation_id"]) in key_of}
            secondary.update(e31_snapshot=str(snap_path),
                             e31_snapshot_sha256=paper_attrs.sha256_file(snap_path),
                             created_file_sha256=paper_attrs.sha256_file(created_path))
        mo_ids = [int(r["source_id"]) for r in scored
                  if r.get("source") == "mo" and str(r.get("source_id") or "").isdigit()]
        mo_created, mo_stats = ({}, None)
        if args.mo_created:
            mo_created, mo_stats = paper_attrs.mo_created_at(
                mo_ids, config.RAW_DIR / "mo", offline=args.mo_offline)
        secondary["mo"] = mo_stats
        for k, a in paper_attrs.secondary_attrs(scored, inat_created, mo_created, snap,
                                                args.rg_as_of).items():
            attrs.setdefault(k, {}).update(a)
        secondary["created_known"] = sum(1 for a in attrs.values() if a.get("created_at"))
        secondary["rg"] = dict(Counter(a.get("rg_at_inat_export") for a in attrs.values()
                                       if "rg_at_inat_export" in a))
    out = paper_attrs.write(Path(args.out), attrs)
    Path(str(out) + ".json").write_text(json.dumps({
        "secondary": secondary,
        "dataset_release": base.cite(), "test": args.test, "finds": len(attrs),
        "ecoregions": eco, "vocabulary": vocab, "season_days": paper_attrs.SEASON_DAYS,
        "core_share": paper_attrs.CORE_SHARE, "bands_km": [b for _, b in paper_attrs.BANDS_KM],
        "tsv_sha256": paper_attrs.sha256_file(out)}, indent=2), encoding="utf-8")
    from collections import Counter
    print(json.dumps({"out": str(out), "finds": len(attrs),
                      "distance_band": Counter(a["distance_band"] for a in attrs.values()),
                      "in_season": Counter(a["in_season"] for a in attrs.values()),
                      "ecoregion": Counter(a["ecoregion"] for a in attrs.values())}, indent=2))


def cmd_paper_score(conn, args) -> None:
    """Every table of the paper's sealed-test analysis from one command (paper_score.py).
    The sealed test opens only under the freeze tag, the tagged config and the frozen code."""
    from pathlib import Path

    from . import paper_score
    from .dataset_release import load_release
    base = _dataset_release(args)
    if base is None:
        raise SystemExit("paper-score needs --release <id>")
    config_doc, body = paper_score.load_config(args.config)
    print(paper_score.config_sha_line(args.config, body), file=sys.stderr)
    if args.freeze_spec:
        # The predictor as it stands, for the config's "freeze" block; reads no scored
        # record, so it never touches a sealed test.
        from . import paper_freeze
        print(json.dumps(paper_freeze.compute(config_doc, base, conn, paper_score.resolve),
                         indent=1))
        return
    test = "val" if args.test == "val" else load_release(args.test, allow_draft=args.allow_draft)
    scored_id = "val" if test == "val" else test.id
    out = Path(args.out) if args.out else (config.DATA_DIR / "research-results" / base.id
                                           / "paper-score" / scored_id)
    sealed = test != "val" and not test.manifest.get("draft")
    if sealed and (out / "report.json").exists():
        raise SystemExit(f"{out / 'report.json'} exists: the sealed test is scored once; "
                         "later additions go to a new --out, labelled post hoc")

    def embed_missing(backbone, photo_ids, px=None):
        if args.embed_missing:
            paper_score.ensure_embedded(conn, backbone, photo_ids, px)
    report = paper_score.run(conn, base, test, config_doc, body, out, attrs_path=args.attrs,
                             allow_code=args.allow_code, embed_missing=embed_missing,
                             resume=args.resume)
    print(json.dumps({"out": str(out), "finds": report["finds"], "post_hoc": report["post_hoc"],
                      "hypotheses": {f: {h: {k: r.get(k) for k in ("p_test", "p_holm", "reject")}
                                         for h, r in hs.items()}
                                     for f, hs in report["hypotheses"].items()}}, indent=2))


def cmd_backbone_screen(conn, args) -> None:
    """The frozen-backbone screen on a release's seeded subset (backbone_screen.py):
    subset (drawn once), embed (only the subset's photos a backbone lacks), score."""
    from . import backbone_screen as bs
    rel = _dataset_release(args)
    if rel is None:
        raise SystemExit("backbone-screen needs --release <id>")
    out = bs.results_dir(rel.id)
    if args.action == "subset":
        doc = bs.make_subset(rel, out, seed=args.seed,
                             reference_records=args.reference_records, cap=args.cap,
                             queries=args.queries)
        print(json.dumps({"subset": str(out / "subset.json"), "species": len(doc["species"]),
                          "species_sha256": doc["species_sha256"],
                          "references": len(doc["references"]), "photos": len(doc["photos"]),
                          "queries": {h: q["by_band"] for h, q in doc["queries"].items()},
                          "errata": doc["dataset_release"].get("errata")}, indent=2))
        return
    subset = bs.load_subset(rel.id)
    backbones = _split(args.backbones)
    if args.action == "embed":
        print(json.dumps(bs.embed(conn, subset, backbones, batch_size=args.batch_size),
                         indent=2))
    else:
        print(json.dumps(bs.score(conn, rel, subset, backbones, _split(args.methods)),
                         indent=2))


def cmd_ood_set(conn, args) -> None:
    """Build the sealed not-a-fungus test set (oodset.py): CC0 / CC BY photos from sources
    the earlier gate never saw, with licences, sources and sha256s in manifest.csv."""
    from pathlib import Path

    from . import oodset
    rel = _dataset_release(args)
    labels = set()
    if rel is not None:
        for sp, g in rel.db.execute("select species, genus from records where included = 1"):
            labels.update(x for x in (sp, g) if x)
    # Every iNat observation that is a MycoMap record (its id at iNat), never drawn.
    mycomap = {str(r[0]) for r in conn.execute(
        "select coalesce(nullif(source_id, ''), observation_id) from records "
        "where source = 'inat'")}
    print(json.dumps(oodset.build(Path(args.out), Path(args.openimages) if args.openimages
                                  else None, [Path(p) for p in _split(args.exclude)],
                                  mycomap, labels), indent=2))


def cmd_external(conn, args) -> None:
    """Published fungi classifiers as outside baselines (replications/fungitastic/published*.py)."""
    from pathlib import Path

    from . import heldout
    from .replications.fungitastic import published as external
    from .replications.fungitastic import published_report as external_report
    models = ([external.model_for(m) for m in _split(args.model)] if getattr(args, "model", None)
              else list(external.MODELS.values()))
    if args.action == "run":
        from .replications.fungitastic import published_release
        rel = _dataset_release(args)
        if rel is None:
            raise SystemExit("mv external run needs --release (v1 for val, v1-test for test)")
        print(json.dumps(published_release.run(
            conn, rel, args.eval, [m.short for m in models],
            fetch_crosswalk=not args.no_fetch, batch_size=args.batch_size,
            vision_results=[Path(p) for p in args.vision_results or []]), indent=2))
        return
    if args.action == "labels":
        for m in models:
            external.check_config(m)
            print(json.dumps(external.write_labels(m), indent=2))
    elif args.action == "coverage":
        out = external_report.coverage_report(conn, args.name, args.split,
                                              [m.short for m in models],
                                              crosswalk=not args.no_crosswalk)
        print(json.dumps(out, indent=2))
    elif args.action == "crosswalk":
        from .replications.fungitastic import crosswalk as gbif
        matcher = gbif.Matcher(interval=1 / args.per_second)
        try:
            print(json.dumps(external_report.fill_crosswalk(
                conn, args.name, args.split, [Path(p) for p in args.results or []],
                vision_backbone=args.vision, models=[m.short for m in models],
                matcher=matcher), indent=2))
        finally:
            matcher.close()
    elif args.action == "predict":
        ids = _heldout_ids(conn, args)
        labeller = heldout.Labeller(conn)
        for m in models:
            out_path = (Path(args.out) if args.out and len(models) == 1 else
                        heldout.bench_dir(conn, args.name) / "external"
                        / f"{m.short}-{args.split or 'all'}.jsonl")
            print(f"{m.backbone} on {len(ids):,} records of {args.name} -> {out_path}")
            print(json.dumps(external.predict_heldout(
                conn, args.name, m, ids, out_path, labeller=labeller, size=args.size,
                batch_size=args.batch_size), indent=2))
    elif args.action == "baseline":
        for m in models:
            out = external.run_comparison(conn, args.comparison, m, batch_size=args.batch_size)
            print(json.dumps({k: v for k, v in out.items() if k != "run"}, indent=2))
        from . import evaluate
        print_scoreboard(evaluate.scoreboard(conn, args.comparison))
    else:
        out = external_report.report(
            conn, args.name, split=args.split,
            results_files=[Path(p) for p in args.results or []],
            vision_backbone=args.vision, models=_split(args.model) if args.model else None,
            with_reference=not args.no_reference, crosswalk=not args.no_crosswalk,
            out_path=Path(args.out) if args.out else heldout.bench_dir(conn, args.name)
            / "reports" / f"external-{args.split}-{heldout.now_iso().replace(':', '')[:15]}.json")
        print(external_report.format_report(out))
        print(f"-> {out['file']}")


def print_heldout_report(out: dict) -> None:
    """The standard summary as text (every table with its n), then as JSON, then where the
    full report (CIs, paired tests, calibration, breakdowns, label audit) was written."""
    from .heldout_summary import format_summary
    print(format_summary(out["summary"]))
    print()
    print(format_f1_and_per_image(out.get("models") or {}))
    print()
    print(json.dumps(out["summary"], indent=2))
    print(f"-> {out['files']['json']}")
    print(f"-> {out['files']['csv']}")

def format_f1_and_per_image(models: dict) -> str:
    """Species macro-F1 and per-image vs per-record species top-1 for each model (the
    numbers the Picek group's papers report), from the report's models section."""
    pct = lambda v: "   -  " if v is None else f"{100 * v:5.1f}%"  # noqa: E731
    lines = ["Species macro-F1, and species top-1 per record vs per photo:",
             f"  {'model':<56} {'macro-F1':>8} {'top-1/record':>12} {'top-1/photo':>11} "
             f"{'F1/photo':>8}"]
    for name, m in models.items():
        rec = (m.get("species") or {}).get("top1") or {}
        img = m.get("per_image") or {}
        lines.append(f"  {name:<56} {pct((m.get('species_macro_f1') or {}).get('macro_f1')):>8} "
                     f"{pct(rec.get('rate')):>12} "
                     f"{pct((img.get('species') or {}).get('rate')):>11} "
                     f"{pct(img.get('species_macro_f1')):>8}")
    return "\n".join(lines)


def cmd_picek_train(conn, args) -> None:
    """Train the Picek group's classifier recipe on our records (retrain.py). Full runs belong
    on a GPU instance; here: a smoke test (--max-steps) or a short run."""
    from datetime import datetime

    from .replications.fungitastic import retrain as picek
    preset = args.preset
    name = args.name or f"picek-{preset}-{datetime.now():%Y%m%d-%H%M%S}"
    cfg = picek.PicekConfig(preset=preset, epochs=args.epochs, lr=args.lr,
                            effective_batch=args.effective_batch, micro_batch=args.micro_batch,
                            val_days=args.val_days, val_max_photos=args.val_max_photos,
                            workers=args.workers, max_steps=args.max_steps,
                            grad_checkpointing=False if args.no_grad_checkpointing else None,
                            seed=args.seed, cache_px=args.cache_px,
                            exclude_benchmarks=args.exclude_benchmarks,
                            release=args.release, allow_draft=args.allow_draft)
    meta = picek.train(conn, open_store(args.source, config.DATA_DIR), args.size, name, cfg,
                       test_days=args.test_days)
    print(json.dumps({k: v for k, v in meta.items() if k != "history"}, indent=2))
    print(f"next: mv embed --backbone {name} --size {args.size}, then mv compare --backbones "
          f"{name} --methods classifier,classifier+month,classifier+month+place --per-image, "
          f"and mv heldout predict --backbone {name} --methods classifier,classifier+month")


def cmd_picek_bench(conn, args) -> None:
    """Measure the replication's speed: the data loader alone (CPU) and the GPU alone."""
    from .replications.fungitastic import retrain as picek
    out = {}
    if not args.gpu_only:
        store = open_store(args.source, config.DATA_DIR)
        items = [(int(pid), path, 0) for pid, path in conn.execute(
            "select photo_id, path from photo_copies where store = ? and size = ? "
            "order by photo_id limit ?", (store.location, args.size, args.photos))]
        out["loader"] = [picek.bench_loader(store, items, args.preset, w, args.photos)
                         for w in _split_ints(args.workers)]
    if not args.loader_only:
        out["gpu"] = []
        for mb in _split_ints(args.micro_batch):
            for gc in ((True, False) if args.both_checkpointing
                       else (not args.no_grad_checkpointing,)):
                try:
                    out["gpu"].append(picek.bench_gpu(args.preset, args.classes, mb,
                                                      args.steps, gc))
                except RuntimeError as e:          # e.g. CUDA out of memory: say so, go on
                    out["gpu"].append({"micro_batch": mb, "grad_checkpointing": gc,
                                       "error": str(e).splitlines()[0][:200]})
                finally:
                    import gc as _gc

                    import torch
                    _gc.collect()
                    torch.cuda.empty_cache()
    print(json.dumps(out, indent=2))


def _split_ints(v: str) -> list[int]:
    return [int(x) for x in _split(v)]


def loo_options(p) -> None:
    p.add_argument("--loo-exclusions", metavar="TSV",
                   help="the person-checked LOO exclusion list (scripts/loo_exclusions.py, "
                        "against the manifest this build freezes); a frozen release needs it")
    p.add_argument("--no-loo-exclusions", metavar="WHO_WHEN",
                   help="instead of the list: Steve's explicit word that there are none")


def release_options(p, errata: bool = True) -> None:
    p.add_argument("--release", metavar="ID",
                   help="read records, labels, photos and splits from this dataset release "
                        "(docs/dataset-release.md), not the live manifest")
    p.add_argument("--allow-draft", action="store_true",
                   help="accept a draft (dry-run) release: exploratory only")
    if errata:                # not yet on the AWS launchers: the instance would not apply it
        p.add_argument("--errata", metavar="TSV",
                       help="the release's erratum (errata.py): leave its records out of every "
                            "split; its sha256 goes into the outputs")


def cmd_paper_inat_cv(args) -> None:
    """E14: iNat's computer vision on a release's finds (photos, public point, date)."""
    from . import dataset_release as dr
    from . import expert_ids as E
    from . import inat_cv
    from . import paper_inat_cv as P
    from datetime import datetime, timezone
    rel = dr.load_release(args.release, allow_draft=args.allow_draft)
    d = P.work_dir(args.name)
    ids_path = d / "ids.txt"
    if args.action == "sample":
        if ids_path.exists() and not args.redo:
            raise SystemExit(f"{ids_path} exists; a drawn sample is never redrawn (--redo)")
        pool = [r["record_key"] for r in rel.db.execute(
            "select record_key, split from records where included = 1 order by record_key")
            if not args.split or r["split"] == args.split]
        ids = P.draw_fallback(pool, args.n, args.seed) if args.n else pool
        print(json.dumps(E.write_ids(ids_path, ids, {"set": args.name, **rel.cite(),
                                                     "seed": args.seed, "n": args.n,
                                                     "split": args.split, "pool": len(pool)}),
                         indent=2))
        return
    ids = E.read_ids(ids_path)[:args.limit] if args.limit else E.read_ids(ids_path)
    taxa = E.load_open_taxa(config.DATA_DIR / E.OPEN_TAXA)
    by_name = E.name_index(taxa)
    recs = {r["record_key"]: dict(r) for r in rel.db.execute("select * from records")}
    truths = {k: E.truth_taxa(recs[k], by_name, taxa) for k in ids}
    client = inat_cv.InatClient(inat_cv.read_jwt(), config.DATA_DIR / "paper-comparisons" /
                                "inat-cv-cache", interval=args.interval,
                                jwt_path=inat_cv.JWT_FILE)
    if rel.manifest.get("test_for") and not args.inat_model:
        raise SystemExit("record the iNat CV model version first: --inat-model '<version, date>'")
    model = {"version": args.inat_model, "noted_at": E.utc(datetime.now(timezone.utc).isoformat())}         if args.inat_model else None
    if Path(config.MANIFEST_PATH).is_file():
        with sqlite3.connect(f"file:{Path(config.MANIFEST_PATH).as_posix()}?mode=ro",
                             uri=True) as mconn:
            roots = P.local_store_roots(mconn)
    else:
        roots = P.local_store_roots()
    reader = P.LocalFirst(roots)     # this machine's copy first, the release's store else
    meta = P.run(rel, args.name, ids, client,
                 lambda pk: rel.derive(pk, "original", store_reader=reader).body, truths,
                 model=model)
    lines = [json.loads(l) for l in (d / "finds.jsonl").open(encoding="utf-8")]
    print(json.dumps({**meta, "photo_reads": dict(reader.reads),
                      "summary": P.summarise(lines)}, indent=2))


def cmd_expert_ids(args) -> None:
    """E31: iNat identifications made before the DNA was visible, scored against it."""
    from . import dataset_release as dr
    from . import expert_ids as E
    rel = dr.load_release(args.release, allow_draft=args.allow_draft)
    d = E.work_dir(args.name)
    ids_path = d / "ids.txt"
    if args.action == "sample":
        if ids_path.exists() and not args.redo:
            raise SystemExit(f"{ids_path} exists; a drawn sample is never redrawn (--redo)")
        pool = [r["source_id"] for r in E.inat_records(rel)
                if not args.split or r["split"] == args.split]
        ids = E.draw_sample(pool, args.n, args.seed) if args.n else sorted(pool, key=lambda s: (len(s), s))
        print(json.dumps(E.write_ids(ids_path, ids, {"set": args.name, **rel.cite(),
                                                     "seed": args.seed, "n": args.n,
                                                     "split": args.split, "pool": len(pool)}),
                         indent=2))
        return
    ids = E.read_ids(ids_path)
    client = E.HistoryClient(E.cache_dir(), max_calls=args.max_calls)
    if args.limit:
        ids = ids[:args.limit]
    d_our, d_val = d / "our_dates.csv", d / "validators.csv"
    if args.action == "dna-dates":
        print(json.dumps(E.dna_dates(
            args.name, ids, args.sql_dir or config.RESEARCH_DIR / "paper" / "e31" / "sql",
            config.required("MV_ORG_SQL_SSH_HOST", "the read-only .org SQL route"),
            args.com_host or config.required("MV_COM_SQL_SSH_HOST",
                                             "the read-only .com SQL route")), indent=2))
    elif args.action == "resolve-logins":
        print(json.dumps({"validator_rows_given_an_id": E.resolve_logins(client, args.name)}))
    elif args.action == "fetch":
        try:
            print(json.dumps(E.fetch(client, ids), indent=2))
        except E.CallBudgetSpent as e:
            print(f"{e}; rerun to continue (answers are cached)")
    elif args.action == "snapshot":
        keys = {r["source_id"]: r["record_key"] for r in E.inat_records(rel)}
        print(json.dumps(E.build_snapshot(client, ids, d / "snapshot.jsonl.gz",
                                          {"set": args.name, **rel.cite()}, keys), indent=2))
    elif args.action == "score":
        push = {int(x) for x in (args.push_accounts or "").split(",") if x.strip()}
        our = args.our_dates or (d_our if d_our.exists() else None)
        val = args.validators or (d_val if d_val.exists() else None)
        if not args.no_answer_key and not args.successors:
            raise SystemExit("score: --successors <the frozen iNat successors TSV> (the answer "
                             "key's taxonomy), or --no-answer-key for the old by-id verdicts")
        from . import errata as errata_mod
        err = errata_mod.read(args.errata) if args.errata else None
        if err is not None:
            errata_mod.check(err, rel)
        summary = E.score(rel, args.name, client, our, val, push,
                          config.DATA_DIR / "secrets" / "e31_identifier_salt.txt",
                          successors=args.successors, errata=err,
                          answer_key=not args.no_answer_key, vocabulary_file=args.vocabulary)
        print(json.dumps({k: summary[k] for k in ("finds", "tier1", "tier2")}, indent=2))


def main(argv: list[str] | None = None) -> int:
    args_in = sys.argv[1:] if argv is None else list(argv)
    if args_in[:1] == ["learning-curve"]:
        # Its own command line (release / run / score / report); it reads the manifest and
        # stored embeddings only.
        from . import learning_curve
        learning_curve.main(args_in[1:])
        return 0
    parser = argparse.ArgumentParser(prog="mv", description="MycoMap Vision data tools")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("learning-curve", add_help=False,
                   help="accuracy against reference records per species (release / run / "
                        "score / report; see mv learning-curve -h)")

    sub.add_parser("export-records", help="pull green records from mycomap.org (read-only)")

    p = sub.add_parser("record-sources", help="record sources from mycomap.org: what an export "
                       "would change (dry run), or --apply (exports and migrates)")
    p.add_argument("--apply", action="store_true")

    p = sub.add_parser("fetch-mo", help="fetch Mushroom Observer image lists, licences and owners "
                       "for MO records (read-only, MO's pace)")
    p.add_argument("--refresh", action="store_true", help="re-fetch records already fetched")
    p.add_argument("--all-regions", action="store_true", help="not only North America")
    p.add_argument("--limit", type=int)

    p = sub.add_parser("mo-image-list", help="CSV of the MO images wanted (for a zip made from "
                       "MO's image store; nothing is downloaded from MO)")
    p.add_argument("--out", required=True)
    p.add_argument("--size", default="large")
    p.add_argument("--store", help="leave out images this store already holds at --size")
    p.add_argument("--all-regions", action="store_true")

    p = sub.add_parser("import-mo-zip", help="store MO image files from a zip (named "
                       "<MO image id>.jpg) as copies of the listed MO photos")
    p.add_argument("--zip", required=True)
    p.add_argument("--dest", help="folder or s3://bucket/prefix (default: the data folder)")
    p.add_argument("--size", default="large")
    p.add_argument("--max-side", type=int, default=1280,
                   help="shrink larger images to this many px (0 = keep as given)")

    p = sub.add_parser("fetch-inat", help="fetch iNat photo lists, licenses and owners")
    p.add_argument("--refresh", action="store_true", help="re-fetch records already fetched")
    p.add_argument("--all-regions", action="store_true", help="not only North America")
    p.add_argument("--limit", type=int)

    p = sub.add_parser("download-photos", help="download photos within iNat's limits")
    p.add_argument("--size", default="medium", choices=["small", "medium", "large"])
    p.add_argument("--all-regions", action="store_true")
    p.add_argument("--limit", type=int)
    p.add_argument("--max-hours", type=float)
    p.add_argument("--dest", help="folder or s3://bucket/prefix (default: the data folder)")
    p.add_argument("--checkpoint-to", help="s3://bucket/key to copy the manifest to every 10 min")
    p.add_argument("--random", action="store_true",
                   help="random order, for a representative sample with --limit")
    p.add_argument("--record-sample", type=int,
                   help="only the photos of this many randomly chosen records")
    p.add_argument("--held-at", choices=["small", "medium", "large"],
                   help="only photos the destination already holds at this other size "
                        "(fetch a sample again at a new size)")
    p.add_argument("--static-day-gb", type=float, default=20,
                   help="day cap for all-rights-reserved photos from static.inaturalist.org "
                        "(default 20, under iNat's 24); raise only by a person's decision. "
                        "The 4 GB hourly cap stays")
    p.add_argument("--open-data-only", action="store_true",
                   help="only photos in iNat's open-data bucket; leaves the capped host's "
                        "daily budget to another downloader")

    p = sub.add_parser("adopt-benchmark-photos",
                       help="register a development benchmark's downloaded photos as copies, so "
                            "copy-photos can put them in S3 instead of fetching them again")
    p.add_argument("--benchmark", required=True, help="e.g. heldout-2026-10-08")

    p = sub.add_parser("copy-photos", help="copy photos we already hold from one store to "
                                           "another (e.g. S3 to this machine), hash-checked")
    p.add_argument("--source", required=True, help="folder or s3://bucket/prefix")
    p.add_argument("--dest", help="folder or s3://bucket/prefix (default: the data folder)")
    p.add_argument("--size", default="large", choices=["small", "medium", "large"])
    p.add_argument("--held-at", choices=["small", "medium", "large"],
                   help="only photos the destination already holds at this other size")

    p = sub.add_parser("aws-launch-downloader",
                       help="download photos on a self-terminating EC2 instance into S3")
    p.add_argument("--size", default="large", choices=["small", "medium", "large"])
    p.add_argument("--max-hours", type=float, default=120)
    p.add_argument("--instance-type", default="t3.small")
    p.add_argument("--static-day-gb", type=float, default=20,
                   help="day cap for the static host on the instance (see download-photos)")

    sub.add_parser("aws-policies",
                   help="print the IAM policies filled in for MV_S3_BUCKET / MV_AWS_REGION")

    sub.add_parser("aws-pull-manifest",
                   help="merge the instance's S3 copies into the local manifest")
    sub.add_parser("aws-backup", help="copy the manifest, embeddings and reports to S3")

    p = sub.add_parser("aws-launch-trainer",
                       help="embed the S3 photos and compare on a self-terminating GPU instance")
    p.add_argument("--backbones", default="bioclip-2",
                   help="comma-separated aliases or specs (default: bioclip-2; 'none' with "
                        "--picek to train only the replication)")
    p.add_argument("--methods", default="nearest,species-mean,linear,hybrid")
    p.add_argument("--size", default="large", choices=["small", "medium", "large"])
    p.add_argument("--max-hours", type=float, default=24,
                   help="time limit; the job stops itself 45 minutes before it (default 24)")
    p.add_argument("--instance-type", default="g6.xlarge",
                   help="default g6.xlarge: the only size the 4-vCPU On-Demand G quota fits")
    p.add_argument("--test-days", type=int, default=28)
    p.add_argument("--finetune", default="bioclip-2",
                   help="backbones (also in --backbones) to fine-tune on the reference records "
                        "(default: bioclip-2; 'none' for no fine-tuning)")
    p.add_argument("--sample-records", type=int,
                   help="rehearsal: run everything on this many random records only "
                        "(its results can't be merged home)")
    p.add_argument("--picek", default="",
                   help="also train the Picek group's classifier recipe (retrain.py): presets "
                        "as preset[@epochs[@cache_px]], e.g. fungitastic-beit-b384@15@440 "
                        "(15 epochs from a 440 px photo cache); add the methods "
                        "classifier,classifier+month to score it")
    p.add_argument("--picek-exclude-benchmarks", default="match", choices=["match", "all"],
                   help="benchmark records the replication leaves out: match (default) = "
                        "exactly what the Vision models leave out (sealed benchmarks), so "
                        "both train on the same records; all = every benchmark's records. "
                        "With --release the release's splits decide, and a mismatch is refused")
    release_options(p, errata=False)  # the Picek stage trains on it; shipped without private.sqlite
    p.add_argument("--dry-run", action="store_true",
                   help="check and build everything locally (code archive, instance script, "
                        "manifest copy, label snapshot, EC2 request) and send nothing")
    p.add_argument("--ec2-check", action="store_true",
                   help="with --dry-run: also ask EC2 with DryRun=True (needs aws login; no "
                        "instance, no cost)")
    p.add_argument("--allow-over-time", action="store_true",
                   help="launch even when the time estimate exceeds --max-hours (the run "
                        "stops at the limit and keeps the stages it finished)")
    p.add_argument("--allow-dirty", action="store_true",
                   help="launch with uncommitted changes (they are NOT sent)")
    p.add_argument("--allow-unpushed", action="store_true",
                   help="launch a commit that is on no remote branch")
    p.add_argument("--spot", action="store_true",
                   help="a one-time Spot instance instead of On-Demand (uses the \"All G and "
                        "VT Spot Instance Requests\" quota); on AWS's 2-minute notice the run "
                        "keeps its finished stages and ends 'interrupted'")
    p.add_argument("--spot-max-price", type=float, metavar="DOLLARS_PER_HOUR",
                   help="with --spot: the most to pay an hour (default: the On-Demand price)")
    p.add_argument("--resume", metavar="RUN",
                   help="continue that run (stopped, interrupted or killed) under its own run "
                        "id: its finished stages are restored, only the rest run; it keeps "
                        "its own backbones, fine-tunes, methods, size and manifest")
    p.add_argument("--seed", type=int, default=0,
                   help="the fine-tune's random seed (default 0; a second seed measures the "
                        "spread between runs)")
    p.add_argument("--public-trainable-only", action="store_true",
                   help="with --release and --finetune: train only on photos the released "
                        "weights may learn from (CC including NC, or permission granted); "
                        "the run records the policy and the photos by licence class")
    p.add_argument("--exclude-photos", metavar="TSV",
                   help="with --release and --finetune: a Human Feedback photo-exclusion export "
                        "(mv feedback export-photo-exclusions); its excluded photos are left out "
                        "of training and the reference (never of the val queries). It ships "
                        "with the run, pinned by its sha256")
    p.add_argument("--exclude-photo-reasons", metavar="R1,R2",
                   help="with --exclude-photos: only its rows with these reasons (an E35 arm, "
                        "e.g. slip)")
    p.add_argument("--photo-crops", metavar="TSV",
                   help="with --exclude-photos: a Recovered labels crop export (mv feedback "
                        "export-photo-crops); each crop of a photo the list leaves out as a "
                        "field slip is an EXTRA view of its record, trained on and embedded "
                        "into the reference. It ships with the run, pinned by its sha256")
    p.add_argument("--no-compare", action="store_true",
                   help="no comparison at the end: for a model trained on every record (no "
                        "val split held out), which reports no accuracy")
    p.add_argument("--manifest", metavar="FILE",
                   help="launch from a copy of this manifest instead of the live one: the one a "
                        "dataset release was cut from (e.g. data/manifest-v1-freeze.sqlite), "
                        "when a later export removed some of its records; the file itself is "
                        "never written")
    p.set_defaults(parser_defaults={k: p.get_default(k) for k in RUN_OWN_OPTIONS})

    p = sub.add_parser("aws-train-job", help="(runs on the trainer instance) embed, compare, "
                                             "upload the results to runs/<run>/")
    p.add_argument("--run-id", required=True)
    p.add_argument("--backbones", required=True)
    p.add_argument("--methods", required=True)
    p.add_argument("--size", default="large", choices=["small", "medium", "large"])
    p.add_argument("--source", required=True, help="s3://bucket holding the photos")
    p.add_argument("--test-days", type=int, default=28)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--readers", type=int, default=16, help="parallel photo reads from S3")
    p.add_argument("--finetune", default="")
    p.add_argument("--picek", default="")
    p.add_argument("--picek-exclude-benchmarks", default="match", choices=["match", "all"])
    p.add_argument("--picek-exclude-ids", help="the ids to leave out with 'all' (shipped)")
    p.add_argument("--picek-labels-hash", help="refuse to train on other labels than these")
    p.add_argument("--picek-release", help="the shipped dataset release the Picek stage uses")
    p.add_argument("--picek-release-manifest", help="sha256 of its MANIFEST.json at launch")
    p.add_argument("--picek-allow-draft", action="store_true")
    p.add_argument("--picek-place-cells",
                   help="the place prior's counts the launch made from the release (shipped)")
    p.add_argument("--picek-place-cells-sha256", help="their sha256 at launch")
    p.add_argument("--release", help="the shipped dataset release the fine-tune trains on")
    p.add_argument("--release-manifest", help="sha256 of its MANIFEST.json at launch")
    p.add_argument("--allow-draft", action="store_true")
    p.add_argument("--sample-records", type=int)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--public-trainable-only", action="store_true")
    p.add_argument("--exclude-photos", help="the photo-exclusion list the launch shipped")
    p.add_argument("--exclude-photos-sha256", help="its sha256 at launch")
    p.add_argument("--exclude-photo-reasons", help="only its rows with these reasons")
    p.add_argument("--photo-crops", help="the specimen-crop list the launch shipped")
    p.add_argument("--photo-crops-sha256", help="its sha256 at launch")
    p.add_argument("--no-compare", action="store_true", help="skip the final comparison")
    p.add_argument("--stop-after-hours", type=float,
                   help="stop cleanly (between batches) after this long and upload what "
                        "finished; set by the launcher to leave time before the hard limit")
    p.add_argument("--spot", action="store_true",
                   help="watch the instance metadata for a Spot interruption notice")
    p.add_argument("--resume", action="store_true",
                   help="restore the stages this run finished before, from its S3 folder")

    p = sub.add_parser("finetune", help="fine-tune a backbone's last blocks on the reference "
                                        "records (smoke test here; full runs on AWS)")
    p.add_argument("--base", required=True, help="an embedded backbone, e.g. bioclip-2")
    p.add_argument("--name", help="default: <base>-ft-<date-time>")
    p.add_argument("--size", default="medium", choices=["small", "medium", "large"])
    p.add_argument("--source", help="folder or s3://bucket/prefix (default: the data folder)")
    p.add_argument("--epochs", type=float, default=1.0)
    p.add_argument("--blocks", type=int, default=4)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--max-steps", type=int)
    p.add_argument("--test-days", type=int, default=28)
    release_options(p)

    from .replications.fungitastic.retrain import PRESETS
    p = sub.add_parser("picek-train", help="train the Picek group's fungi classifier recipe "
                                           "(FungiTastic / DF20) on our records (retrain.py)")
    p.add_argument("--preset", default="fungitastic-beit-b384", choices=sorted(PRESETS))
    p.add_argument("--name", help="default: picek-<preset>-<date-time>")
    p.add_argument("--size", default="large", choices=["small", "medium", "large"])
    p.add_argument("--source", help="folder or s3://bucket/prefix (default: the data folder)")
    p.add_argument("--epochs", type=int, help="default: the preset's (50; DF20 100)")
    p.add_argument("--lr", type=float, help="default: the preset's")
    p.add_argument("--max-steps", type=int, help="stop after this many optimizer steps (smoke)")
    p.add_argument("--effective-batch", type=int, default=256)
    p.add_argument("--micro-batch", type=int, default=16)
    p.add_argument("--val-days", type=int, default=28,
                   help="validation slice: the last days before the comparison cutoff")
    p.add_argument("--val-max-photos", type=int, help="cap the validation pass (smoke)")
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--no-grad-checkpointing", action="store_true")
    p.add_argument("--exclude-benchmarks", default="match", choices=["match", "all"],
                   help="match (default): leave out what the Vision models leave out "
                        "(sealed benchmarks); all: every benchmark's records")
    release_options(p, errata=False)      # reads the release by id (retrain.py), not here
    p.add_argument("--cache-px", type=int,
                   help="resize the training photos once to this shorter side on local disk "
                        "(e.g. 440) and train from those; off by default")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--test-days", type=int, default=28)

    p = sub.add_parser("picek-bench", help="the replication's speed: data loader (CPU) and "
                                           "GPU measured apart")
    p.add_argument("--preset", default="fungitastic-beit-b384", choices=sorted(PRESETS))
    p.add_argument("--source", help="folder or s3://bucket/prefix (default: the data folder)")
    p.add_argument("--size", default="large", choices=["small", "medium", "large"])
    p.add_argument("--photos", type=int, default=512)
    p.add_argument("--workers", default="1,4", help="loader worker counts to try")
    p.add_argument("--micro-batch", default="16", help="micro-batch sizes to try on the GPU")
    p.add_argument("--classes", type=int, default=18000)
    p.add_argument("--steps", type=int, default=20)
    p.add_argument("--no-grad-checkpointing", action="store_true")
    p.add_argument("--both-checkpointing", action="store_true",
                   help="measure with and without gradient checkpointing")
    p.add_argument("--loader-only", action="store_true")
    p.add_argument("--gpu-only", action="store_true")

    p = sub.add_parser("manifest-freeze", help="a fixed copy of the manifest for a release "
                                               "cut (the LOO list and the build both use it)")
    p.add_argument("--out", required=True)

    p = sub.add_parser("aws-launch-dataset-build",
                       help="cut a dataset release on a self-terminating instance in the "
                            "bucket's region (reads every original for the derived hashes)")
    p.add_argument("--name", required=True, help="v1, v2 ... (or a dry-<stamp> draft)")
    p.add_argument("--freeze-approved", help="who gave the freeze trigger, and when")
    p.add_argument("--val-weeks", type=int, default=8)
    p.add_argument("--val-cutoff", help="YYYY-MM-DD: validated after it = val")
    p.add_argument("--exclusions", action="append", default=[],
                   help="a person-checked review list (TSV); repeat")
    loo_options(p)
    p.add_argument("--manifest", help="ship this manifest file as the one the release freezes "
                                      "(the copy the LOO list was written against); default: a "
                                      "snapshot of the live manifest now")
    p.add_argument("--instance-type", default="c7i.2xlarge")
    p.add_argument("--max-hours", type=float, default=6)
    p.add_argument("--allow-dirty", action="store_true")
    p.add_argument("--allow-unpushed", action="store_true")

    p = sub.add_parser("aws-launch-dhash-index",
                       help="write a release's dHash index (every included photo) to s3 on a "
                            "self-terminating instance in the bucket's region")
    p.add_argument("id", help="the release, e.g. v1 (its kept copy must be in s3)")
    p.add_argument("--instance-type", default="c7i.2xlarge")
    p.add_argument("--max-hours", type=float, default=4)
    p.add_argument("--allow-dirty", action="store_true")
    p.add_argument("--allow-unpushed", action="store_true")

    p = sub.add_parser("aws-dataset-build-job", help="(runs on the dataset-build instance)")
    p.add_argument("--build-id", required=True)
    p.add_argument("--request", required=True)
    p.add_argument("--bucket", required=True)

    p = sub.add_parser("export-onnx", help="write models/<backbone>.onnx (+ .onnx.json): the "
                                           "image tower as ONNX, checked against torch "
                                           "(MV_EMBED_ONNX on the server)")
    p.add_argument("--backbone", required=True)
    p.add_argument("--out", default=None, help="folder (default: data/models)")
    p.add_argument("--precision", choices=("fp32", "int8"), default="fp32",
                   help="fp32 (default: torch's vectors exactly, ~2x faster on CPU) or int8 "
                        "(refused unless it matches torch to cosine 0.99)")
    p = sub.add_parser("int8-check", help="score a release's val records with float16 and "
                                          "int8 reference vectors (box memory option)")
    p.add_argument("--backbone", required=True)
    p.add_argument("--methods", default="nearest,nearest+mean")
    p.add_argument("--json", action="store_true")
    release_options(p)

    p = sub.add_parser("standard-summary", help="Steve's standard tables (top 1/3/5/10, s.l., "
                                                "depth bands) for a saved comparison")
    p.add_argument("--comparison", required=True)
    p.add_argument("--json", action="store_true")

    p = sub.add_parser("model-sanity", help="the pre-declared sanity gate for a new model on "
                                            "its dataset release (docs/retrain-v1.md)")
    p.add_argument("--backbone", required=True, help="the fine-tuned model, e.g. "
                                                     "bioclip-2-ft-<run>")
    p.add_argument("--comparison", required=True, help="its comparison on the release")
    p.add_argument("--method", default="nearest+mean")
    p.add_argument("--cpu-photos", type=int, default=0,
                   help="also time N val photos on the CPU (start with CUDA_VISIBLE_DEVICES=-1)")
    p.add_argument("--source", help="photo store for --cpu-photos (default: the data folder)")
    p.add_argument("--json", action="store_true")
    release_options(p)

    p = sub.add_parser("aws-pull-trainer", help="bring a trainer run home (or the stages a "
                                                "stopped one finished): its complete "
                                                "embeddings replace the local ones (archived)")
    p.add_argument("--run", required=True, help="the run id aws-launch-trainer printed")

    p = sub.add_parser("embed", help="one vector per photo with a frozen backbone")
    p.add_argument("--backbone", required=True,
                   help="an alias (mv models) or timm:<name> / open_clip:<name>")
    p.add_argument("--size", default="large", choices=["small", "medium", "large"])
    p.add_argument("--source", help="folder or s3://bucket/prefix (default: the data folder)")
    p.add_argument("--all-regions", action="store_true")
    p.add_argument("--limit", type=int)
    p.add_argument("--batch-size", type=int, default=32)

    p = sub.add_parser("archive-embeddings",
                       help="set backbones' embeddings aside (kept in data/embeddings-archive), "
                            "e.g. to embed the same photos again at another size")
    p.add_argument("--backbones", required=True, help="comma-separated aliases or names")
    p.add_argument("--label", required=True, help="e.g. medium; names the archive folder")

    p = sub.add_parser("compare", help="score backbones x methods on the same photos "
                                       "(newest weeks vs older records); saves to the scoreboard")
    p.add_argument("--backbones", required=True, help="comma-separated aliases or specs")
    p.add_argument("--methods", default="nearest", help="comma-separated: nearest, species-mean")
    p.add_argument("--test-days", type=int, default=28)
    p.add_argument("--max-test", type=int, help="sample this many test records")
    p.add_argument("--answer-key", choices=("species-rank-2026-10-18", "exact"),
                   default="species-rank-2026-10-18",
                   help="how a species answer counts (name_equiv): species rank, one writing, "
                        "hybrid parents (default), or exact names (v1's published numbers)")
    p.add_argument("--name-scores", action="store_true",
                   help="also score names s.l. and as species complexes (name_equiv.py, beta)")
    p.add_argument("--synonymy", metavar="FILE",
                   help="with --name-scores: also a species 'mycomap' column, an earlier name "
                        "read as its current name by this mycomap.org synonymy snapshot "
                        "(mv fetch-synonymy); every other column is unchanged")
    p.add_argument("--no-sets", action="store_true",
                   help="don't fit likely sets (likely.py) into the calibration")
    p.add_argument("--per-image", action="store_true",
                   help="also answer every test photo on its own (top-1 per rank and species "
                        "macro-F1 per photo, as the Picek group reports)")
    p.add_argument("--test-release", metavar="ID",
                   help="with --release: score this test release (e.g. v1-test) against the "
                        "release's train + val instead of its val split")
    p.add_argument("--into", metavar="COMPARISON",
                   help="add the runs to this saved comparison (same records only; replaces "
                        "a run of the same backbone and method there)")
    p.add_argument("--reference", choices=("all", "public-trainable"), default="all",
                   help="with --release: public-trainable keeps only the reference photos the "
                        "public model may learn from (CC incl. NC, or ARR with permission); "
                        "the scored records are unchanged (paper E23/E23b)")
    p.add_argument("--twins", metavar="FILE",
                   help="cross-post twin groups (mv twin-groups): record-grouped methods "
                        "(nearest+mean-records*) count an MO/iNat cross-post as one specimen")
    p.add_argument("--no-twins", action="store_true",
                   help="score record-grouped methods without twin groups (every record its "
                        "own specimen)")
    release_options(p)

    p = sub.add_parser("fetch-synonymy", help="mycomap.org's synonym list (read-only) into "
                                              "the state file compare --synonymy reads")
    p.add_argument("--out", metavar="FILE",
                   help="where to keep it (default: <release root>/state/mycomap-synonymy.json "
                        "on the box, beside the manifest elsewhere)")
    p.add_argument("--base-url", help="mycomap.org's address (default: MV_ORG_BASE_URL or "
                                      "the live site)")

    p = sub.add_parser("twin-groups", help="cross-post twin groups of a dataset release "
                                           "(twins.py): the file record-grouped scoring reads")
    p.add_argument("--release", required=True)
    p.add_argument("--errata", metavar="TSV", help="its records never pair (skipped)")
    p.add_argument("--exclude-photos", metavar="TSV", required=True,
                   help="photo keys that never pair (the micrograph list)")
    p.add_argument("--splits", default="train",
                   help="comma list: pairs whose two records are in these splits "
                        "(train for val scoring; train,val for the served or sealed-test "
                        "reference)")
    p.add_argument("--out", required=True)
    p.add_argument("--allow-draft", action="store_true")

    p = sub.add_parser("screen", help="embed candidate backbones one after another (skipping "
                                      "any that fail), then compare them with the baselines")
    p.add_argument("--candidates", required=True, help="comma-separated aliases or specs")
    p.add_argument("--baselines", default="", help="already-embedded backbones to include")
    p.add_argument("--methods", default="nearest,species-mean")
    p.add_argument("--size", default="medium", choices=["small", "medium", "large"])
    p.add_argument("--source", help="folder or s3://bucket/prefix (default: the data folder)")
    p.add_argument("--batch-size", type=int, default=16)

    p = sub.add_parser("paper-inat-cv", help="(paper E14) iNat's computer vision on a release's "
                                             "finds: every photo at <= 1024 px, the public point "
                                             "and date (needs data/secrets/inat_jwt.txt)")
    p.add_argument("action", choices=["sample", "run"])
    p.add_argument("--release", default="v1")
    p.add_argument("--allow-draft", action="store_true")
    p.add_argument("--name", required=True, help="the set's folder under "
                   "data/paper-comparisons/e14/, e.g. v1-val-pilot or v1-test")
    p.add_argument("--n", type=int, help="sample: how many (default: every included find)")
    p.add_argument("--seed", type=int, default=20261013)
    p.add_argument("--split", help="sample: only this split (val for the pilot)")
    p.add_argument("--redo", action="store_true")
    p.add_argument("--limit", type=int, help="run: only the first N finds (tests)")
    p.add_argument("--interval", type=float, default=7.5, help="run: seconds between iNat "
                   "requests (default 7.5: 8 a minute)")
    p.add_argument("--inat-model", help="run: iNat's CV model version and release date, as "
                   "iNat states it (required on a test release)")

    p = sub.add_parser("expert-ids", help="(paper E31) iNat identifications made before the DNA "
                                          "was visible, by high-volume identifiers, against "
                                          "the DNA name; public API, no token")
    p.add_argument("action", choices=["sample", "dna-dates", "fetch", "resolve-logins",
                                      "snapshot", "score"])
    p.add_argument("--release", default="v1")
    p.add_argument("--allow-draft", action="store_true")
    p.add_argument("--name", required=True, help="the set's folder under "
                   "data/paper-comparisons/e31/, e.g. v1-random10000 or v1-test")
    p.add_argument("--n", type=int, help="sample: how many (default: every iNat record)")
    p.add_argument("--seed", type=int, default=20261013)
    p.add_argument("--split", help="sample: only this split")
    p.add_argument("--redo", action="store_true", help="sample: draw again (never on a "
                   "sample already used)")
    p.add_argument("--limit", type=int, help="fetch/snapshot only the first N ids (tests)")
    p.add_argument("--max-calls", type=int, help="stop after this many iNat requests")
    p.add_argument("--our-dates", type=Path, help="score: CSV observation_id,source,at from "
                   ".org/.com (sequence created, name push)")
    p.add_argument("--validators", type=Path, help="score: CSV observation_id,inat_user_id")
    p.add_argument("--push-accounts", help="score: iNat user ids of MycoMap's push accounts")
    p.add_argument("--successors", type=Path, help="score: the frozen iNat successors TSV "
                   "(taxon_id, current_ids) for the shared answer key's taxonomy")
    p.add_argument("--errata", type=Path, help="score: the release's erratum TSV; its records "
                   "are listed but not scored")
    p.add_argument("--vocabulary", type=Path, help="score: the shared label-vocabulary file "
                   "(one label a line; default: included labels after --errata)")
    p.add_argument("--no-answer-key", action="store_true", help="score: verdicts by iNat "
                   "taxon id only (E31's method before 18 Oct)")
    p.add_argument("--sql-dir", type=Path, help="dna-dates: the SQL templates (default: "
                   "paper/e31/sql in the research checkout)")
    p.add_argument("--com-host", help="dna-dates: ssh host of the read-only .com SQL route "
                   "(default MV_COM_SQL_SSH_HOST)")

    p = sub.add_parser("inat-baseline",
                       help="add iNat's computer vision to a comparison, on the same records "
                            "(needs a 24-hour token in data/secrets/inat_jwt.txt)")
    p.add_argument("--comparison", required=True, help="comparison id from mv scoreboard")

    p = sub.add_parser("refresh", help="the weekly loop: export, fetch, taxonomy of new genera, "
                                       "download, embed, compare")
    p.add_argument("--scope", default="new", choices=["new", "all"],
                   help="download photos of new records only (laptop) or every missing photo")
    p.add_argument("--dest", help="folder or s3://bucket/prefix (default: the data folder)")
    p.add_argument("--size", default="medium", choices=["small", "medium", "large"])
    p.add_argument("--backbones", default="", help="default: every backbone already embedded")
    p.add_argument("--no-compare", action="store_true")
    p.add_argument("--no-taxonomy", action="store_true",
                   help="skip asking iNat about genera new since the last lookup")
    p.add_argument("--taxonomy-minutes", type=float, default=20,
                   help="stop asking iNat about new genera after this long; the next "
                        "refresh carries on (default 20)")

    sub.add_parser("candidates", help="export records awaiting validation on .org")
    p = sub.add_parser("predict-pending",
                       help="identify records awaiting validation, to check once they're green")
    p.add_argument("--backbone", required=True)
    p.add_argument("--method", default="hybrid")
    p.add_argument("--limit", type=int, help="newest candidates first")
    p = sub.add_parser("nightly", help="(server box) the nightly update: last runs and layer "
                       "size; --plan shows tonight's changes; --now runs it within a minute")
    p.add_argument("--plan", action="store_true",
                   help="read mycomap.org and print what tonight would change, changing nothing")
    p.add_argument("--now", action="store_true", help="ask the running server to update now")
    p.add_argument("--accept-removals", action="store_true",
                   help="with --now: take an answer that removes more records than the limit")
    sub.add_parser("prospective", help="how advance predictions fared once the DNA came in")
    p = sub.add_parser("early-answers", help="answers Vision gave an observation before its "
                       "DNA verdict, scored once it turned green: summary, score, or backfill "
                       "(a dry run unless --apply)")
    p.add_argument("action", nargs="?", default="report", choices=["report", "score", "backfill"])
    p.add_argument("--store", help="the kept answers (default: state/early-answers.sqlite on "
                                   "the box, beside the manifest elsewhere)")
    p.add_argument("--manifest", help="the manifest whose green records decide (default: "
                                      "MV_MANIFEST); read only")
    p.add_argument("--json", action="store_true", help="report: the aggregates as JSON")
    p.add_argument("--answers", help="backfill: an observation-answers.sqlite to recover from")
    p.add_argument("--org-runs", help="backfill: mycomap.org's record_vision_runs as JSON lines "
                                      "(early_answers.ORG_RUNS_SQL)")
    p.add_argument("--org-sql", action="store_true", help="backfill: read record_vision_runs "
                   "through the read-only SQL route (MV_ORG_SQL_SSH_HOST); the preview also "
                   "reads .org's first green moments there")
    p.add_argument("--org-model", help="backfill: backbone/method of a .org run whose answers "
                   "version the answer cache does not know (the model served by default then)")
    p.add_argument("--apply", action="store_true", help="backfill: keep the new rows (refused "
                                                        "for a source imported before)")
    p = sub.add_parser("gpu-worker", help="whether the GPU worker is locked out after a wrong "
                                          "answer (status), or let it back in (allow)")
    p.add_argument("action", nargs="?", default="status", choices=["status", "allow"])
    p.add_argument("--file", help="the lock file (default: in state/ on the box, beside the "
                                  "manifest elsewhere)")
    p = sub.add_parser("identify-log", help="the append-only log of every answer Vision gave "
                       "or served: rows per path, the first answer per observation (paper), "
                       "or a one-off labelled import of older stores")
    p.add_argument("action", nargs="?", default="summary", choices=["summary", "first", "import"])
    p.add_argument("--log", help="the log (default: state/identify-log.sqlite on the box, "
                                 "beside the manifest elsewhere)")
    p.add_argument("--source", choices=["inat", "mo"], help="first: only this source")
    p.add_argument("--since", help="first: only observations first answered at or after this "
                                   "UTC time (ISO 8601)")
    p.add_argument("--out", help="first: write the TSV here")
    p.add_argument("--answers", action="store_true", help="import: observation-answers.sqlite "
                   "rows, as answered at or before their answered_at")
    p.add_argument("--answers-file", help="import: that store (default: beside the log)")
    p.add_argument("--runs", action="store_true", help="import: the run links the owner index "
                   "lists, as answered at or before their answered_at")
    p = sub.add_parser("confused-with", help="mycomap.org's \"misidentified as\" table behind "
                       "the \"often confused with\" notes: state, a name's note, or --fetch")
    p.add_argument("names", nargs="*", help="species names to look up in the cached table")
    p.add_argument("--fetch", action="store_true", help="read mycomap.org now (public, no key)")

    p = sub.add_parser("scoreboard", help="saved comparison results")
    p.add_argument("--comparison", help="only this comparison id")

    p = sub.add_parser("calibrate-sets", help="fit likely sets (a list holding the right name "
                       "about 9 times in 10) into a saved comparison's own rows")
    p.add_argument("--comparison", required=True, help="comparison id from mv scoreboard")
    p.add_argument("--backbone", help="only this backbone's rows")
    p.add_argument("--method", help="only this method's rows")
    p = sub.add_parser(
        "calibration", help="copy a model's calibration onto another model (calcopy.py)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        description="Copy the calibration serving reads (eval_runs rows, evaluate."
        "latest_calibration) from one model to another, e.g. the step-1 BioCLIP 2.5 "
        "fine-tune's onto MycoMap Vision v2 (Steve, 2026-11-07).",
        epilog="On the server box the manifest is the nightly layer's (the live one):\n"
        "  1. stop the service: sudo systemctl stop mycomap-vision\n"
        "  2. back it up: sqlite3 <manifest> \".backup <manifest>.bak-<stamp>.sqlite\"\n"
        "  3. run with --dry-run and read what it would write\n"
        "  4. run again without --dry-run (one transaction: all rows or none)\n"
        "  5. start the service; the model's index rebuilds with the new calibration.\n"
        "Undo: restore the backup with the service stopped, or delete the rows it printed.\n"
        "Nothing is overwritten: if the target already has a row for a method the copy\n"
        "writes, it refuses unless --replace (the copies are then newer rows, read first;\n"
        "the old rows stay).")
    calsub = p.add_subparsers(dest="action", required=True)
    q = calsub.add_parser("copy", help="copy one model's calibration rows to another model")
    q.add_argument("--from", dest="source", required=True,
                   help="the backbone whose calibration is copied")
    q.add_argument("--to", dest="target", required=True, help="the backbone it is copied to")
    q.add_argument("--note", required=True, help="why (kept with each row)")
    q.add_argument("--by", help="who (kept with each row; default: this login)")
    q.add_argument("--manifest", help="the manifest written to (default: the served one, on "
                   "the box the nightly layer's)")
    q.add_argument("--from-manifest", help="read the source's rows from this manifest "
                   "(opened read-only; default: --manifest)")
    q.add_argument("--from-file", help="a calibration file instead of rows (the step-1 "
                   "<backbone>.calibration-v1-val.json format: photos_only and place blocks)")
    q.add_argument("--methods", help="only these methods (comma list)")
    q.add_argument("--replace", action="store_true",
                   help="add the copies even where the target has rows of its own")
    q.add_argument("--dry-run", action="store_true",
                   help="print what would be written; open the manifest read-only")

    p = sub.add_parser("scoreboard-export", help="one model's rows of a comparison as JSON "
                       "(e.g. the iNat baseline, for the server box)")
    p.add_argument("--comparison", required=True, help="comparison id from mv scoreboard")
    p.add_argument("--backbone", default="external:inat-cv",
                   help="whose rows (default: the iNat baseline)")
    p.add_argument("--out", help="write to this file (default: standard output)")
    p = sub.add_parser("scoreboard-import", help="(server box) add rows from scoreboard-export "
                       "to a comparison this machine has; '-' reads standard input")
    p.add_argument("file", help="the export, or - for standard input")
    p = sub.add_parser("benchmark-export", help="a held-out report's, or a release "
                       "comparison's, aggregates (no record ids, names, observers or places) "
                       "for the server box's Results page")
    p.add_argument("--report", help="a report-*.json from mv heldout report")
    p.add_argument("--comparison", help="a comparison on a frozen dataset release (mv compare "
                   "--release); its reproducibility is reproduced-on-<release>")
    p.add_argument("--split", choices=("val", "test"), default="val",
                   help="with --comparison: val (the release's own) or test (a test release)")
    p.add_argument("--sealed", action="store_true",
                   help="with --comparison: a sealed test release, scored once")
    p.add_argument("--out", help="write to this file (default: standard output)")
    p.add_argument("--reproducibility", default="exploratory-pre-freeze",
                   help="exploratory-pre-freeze (default) or reproduced-on-<release>")
    p = sub.add_parser("benchmark-import", help="(server box) add a benchmark-export to the "
                       "site; '-' reads standard input")
    p.add_argument("file", help="the export, or - for standard input")
    p = sub.add_parser("experiments-check", help="check the experiment registry's entries "
                       "(the private research checkout) before committing; exit 1 on any bad one")
    p.add_argument("dir", nargs="?", help="the experiments folder (default: the research "
                                         "checkout's experiments/)")
    sub.add_parser("models", help="known backbones, photos embedded, methods")

    p = sub.add_parser("trees", help="tree identification (trees.py): make the tree list's "
                       "text vectors after editing it, show the list, or name one tree")
    p.add_argument("action", choices=["build", "show", "identify"])
    p.add_argument("photos", nargs="*", help="identify: up to three photos of one tree")
    p.add_argument("--region", help="identify: the state or province, e.g. IN or ON")

    p = sub.add_parser("life", help="names for anything living (life.py): make the folder "
                       "MV_LIFE_DIR names, or show one")
    p.add_argument("action", choices=["build", "show", "places"],
                   help="places: the website's state or province grid (site_life.py), into "
                        "the folder, from --boundaries (or --from-records)")
    p.add_argument("folder")
    p.add_argument("--measured", help="build: data/ecology-names, the measurement's own folder")
    p.add_argument("--list", choices=["here", "full"], default="here",
                   help="build: species recorded in the US or Canada (default), or every name")
    p.add_argument("--boundaries", nargs="+", metavar="FILE",
                   help="places: boundary files whose features carry stateCode, e.g. US Census "
                        "counties and StatCan census divisions (docs/life.md)")
    p.add_argument("--from-records", action="store_true",
                   help="places: the old grid from the reference records' own states (wrong "
                        "where a state has few records; a fallback only)")

    p = sub.add_parser("fungus-gate", help="the not-a-fungus gate in front of Identify: build "
                       "its BioCLIP 2 text vectors with thresholds (tune them on DEV only), or "
                       "show the saved one")
    p.add_argument("action", choices=["build", "show", "embed", "tune"],
                   help="build/show the saved gate; embed photos through the serving fork; "
                        "tune: fit the probe and pick thresholds on DEV (fungusgate_tune.py)")
    p.add_argument("--list", help="embed: key<TAB>path per line")
    p.add_argument("--backbone", default="bioclip-2-ft-20261007-165400",
                   help="embed: the fine-tuned model whose fork gives base vectors")
    p.add_argument("--out", help="embed: the .npz to write; tune: the folder for gate + report")
    p.add_argument("--dev", help="tune: DEV photo vectors (.npz from embed)")
    p.add_argument("--ood", help="tune: not-a-fungus photo vectors (.npz from embed)")
    p.add_argument("--ood-manifest", help="tune: the not-a-fungus set's manifest CSV")
    p.add_argument("--exclude", help="tune: TSV of reference records that are not iNat records "
                                     "(observation_id column); their animal/plant photos are "
                                     "the probe's negatives")
    p.add_argument("--negatives", help="tune: extra negative vectors (.npz from embed)")
    p.add_argument("--benchmark", default="heldout-2026-10-08")
    p.add_argument("--embeddings-root", help="tune: the frozen base's reference embeddings")
    p.add_argument("--frozen-base", default="bioclip-2",
                   help="tune: the frozen base model the gate reads, as the serving fork gives "
                        "it: the base at the served model's input size (bioclip-2 for a 224 px "
                        "fine-tune, bioclip-2-336 for the 336 px one); the --dev, --ood and "
                        "--negatives files must hold that base's vectors")
    p.add_argument("--on-served", default=None, metavar="BACKBONE",
                   help="tune: the lighter gate, a probe on this served backbone's own vectors "
                        "(no second set of weights at serve time)")
    p.add_argument("--max-lost-share", type=float, default=0.0,
                   help="tune --release: the share of deciding DEV records allowed to lose their "
                        "answer (the declared rule; 0 = none, paper E10 v1: 0.001)")
    p.add_argument("--text-from", help="tune: a folder with a saved gate whose text vectors to "
                                       "reuse (skips loading BioCLIP 2's text tower)")
    p.add_argument("--not-fungus", type=float, default=0.0,
                   help="p(fungus) below this: not a fungus (no answer)")
    p.add_argument("--unsure", type=float, default=0.0,
                   help="p(fungus) below this: not sure (names, no chance)")
    p.add_argument("--probe", default=None,
                   help="an .npz with a linear probe's w and b on the base model's vectors "
                        "(fungusgate.fit_logistic)")
    p.add_argument("--mode", default="zero-shot", choices=["zero-shot", "probe", "both"],
                   help="which scores make p(fungus); probe and both need --probe")
    p.add_argument("--tuned-on", default="", help="where the thresholds came from (provenance)")
    p.add_argument("--note", default="")
    release_options(p)            # with --errata: its records are never probe positives

    p = sub.add_parser("photo-tagger", help="the photo-type tagger on Identify (micrograph "
                       "and label photos left out of the answer): build its file from "
                       "the research output, or show the one MV_PHOTO_TAGGER names")
    p.add_argument("action", choices=["build", "show"])
    p.add_argument("--model", help="build: the research tagger's model.npz (PT_OUT/t20 for "
                                   "the bioclip-2-336 gate; PT_OUT/t10 for bioclip-2)")
    p.add_argument("--bands", help="build: the bands json made for that model "
                                   "(PT_OUT/t21_336_bands.json; PT_OUT/t13_v2_seed.json)")
    p.add_argument("--out", help="build: the .npz to write (default data/models/"
                                 "photo-tagger.npz); show: the file to show")

    p = sub.add_parser("serve", help="run the API for the frontend")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8010)

    sub.add_parser("fetch-place-fallback", help="records .org gives no place: ask iNat (place "
                                                "ids) and MO (location name) whether they are "
                                                "North American; read-only, polite pace")

    p = sub.add_parser("fetch-mo-points", help="each MO record's public point (shown GPS, else "
                                               "its location box) for dataset releases; "
                                               "anonymous, MO's pace (~5 s a request)")
    p.add_argument("--refresh", action="store_true", help="read every MO record again")
    p.add_argument("--limit", type=int)

    p = sub.add_parser("twins", help="the MO <-> iNat cross-post twin table a linked "
                                     "observation leaves out (twins.py), from a dHash index")
    p.add_argument("--dhash-index", required=True, metavar="NPZ",
                   help="photo_key + dhash per photo (dhash.save_index), e.g. v1's")
    p.add_argument("--links", metavar="TSV", help="columns inat, mo: observations the sites "
                   "link as one find (iNat's Mushroom Observer URL field, MO's link to iNat)")
    p.add_argument("--out", help="default: <data>/twins.npz")

    p = sub.add_parser("release", help="publish what the site serves (manifest, embeddings, "
                                       "fine-tuned weights) to s3://<bucket>/releases/<id>/")
    p.add_argument("--backbones", required=True, help="comma list of backbones to serve")
    p.add_argument("--label", help="appended to the release id, e.g. bioclip2-full")
    p.add_argument("--make-current", action="store_true",
                   help="also point releases/current.json at it (the box pulls that one)")
    p.add_argument("--int8-vectors", action="store_true",
                   help="ship the reference vectors as int8 + a scale each: half the box's "
                        "vector memory (Steve, 2026-10-12; accuracy: mv int8-check)")
    p.add_argument("--twin-groups", metavar="FILE",
                   help="cross-post twin groups (mv twin-groups --splits train,val), shipped "
                        "as twin-groups.tsv: the served nearest+mean-records-balanced needs "
                        "them")

    p = sub.add_parser("dataset", help="dataset releases for research: frozen, verifiable "
                                       "snapshots (docs/dataset-release.md)")
    p.add_argument("--root", help="where releases live (default data/research-releases)")
    dsub = p.add_subparsers(dest="action", required=True)
    q = dsub.add_parser("build", help="cut a release from a private copy of the manifest")
    q.add_argument("--name", help="v1, v2, v1-test ... (frozen; needs --freeze-approved); "
                                  "default: a draft dry-<stamp>")
    q.add_argument("--dry-run", action="store_true", help="a draft: counts and would-be hashes")
    q.add_argument("--freeze-approved", help="who gave the freeze trigger, and when")
    q.add_argument("--manifest", help="the manifest to copy (default: MV_MANIFEST_PATH)")
    q.add_argument("--exclusions", action="append", default=[],
                   help="a person-checked review list (TSV: kind, key, reason, note); repeat")
    q.add_argument("--recipes", default="original,long500-q90")
    q.add_argument("--derive", default="all",
                   help="derived hashes for 'all' included photos, 'none', or a number (drafts)")
    q.add_argument("--val-cutoff", help="YYYY-MM-DD: validated after it = val")
    q.add_argument("--val-weeks", type=int, default=8,
                   help="without --val-cutoff: the newest N weeks of validations are val")
    q.add_argument("--all-regions", action="store_true", help="not only North America")
    q.add_argument("--test-for", metavar="RELEASE",
                   help="a test release for this one: only --ids, all 'test', disjoint from it")
    q.add_argument("--ids", help="CSV with observation_id (or record_key): the test records")
    q.add_argument("--base-dhash", help="a test release: the --test-for release's dHash index "
                                        "(`mv dataset pull-dhash-index <id>`); flags near-copies")
    loo_options(q)
    q.add_argument("--twin-exclude-photos", metavar="TSV",
                   help="a test release: base photos (photo_key column, e.g. the base's "
                        "micrograph list) that never make a cross-post twin")
    q = dsub.add_parser("dhash-index", help="dHash every included photo of a release, here "
                                            "(a large release: mv aws-launch-dhash-index)")
    q.add_argument("id")
    q.add_argument("--out", help="default data/research-release-extras/<id>/dhash-index.npz")
    q = dsub.add_parser("pull-dhash-index", help="download a release's dHash index from s3 "
                                                 "and check its sha256")
    q.add_argument("id")
    q = dsub.add_parser("errata", help="write a release's erratum TSV (errata.py): MO finds "
                                       "held as iNat records, labels that are no fungus, "
                                       "MO-iNat cross-post twins straddling train and val")
    q.add_argument("id")
    q.add_argument("--out", required=True, help="the TSV to write (never overwritten)")
    q.add_argument("--reasons", default="mo_twin_as_inat,nonfungal_label",
                   help="which rules (default both; mo_twin_as_inat alone remakes v1's first "
                        "erratum)")
    q.add_argument("--base", metavar="TSV", help="an earlier erratum of the release whose rows "
                   "the new revision carries unchanged (new reasons skip its records)")
    q.add_argument("--dhash-index", metavar="NPZ", help="crosspost_twin: the release's dHash "
                   "index (default: research-release-extras/<id>/dhash-index.npz)")
    q.add_argument("--exclude-photos", metavar="TSV", help="crosspost_twin: photo keys "
                   "(photo_key column) that never pair, e.g. the micrograph list")
    q = dsub.add_parser("label-vocabulary", help="write the label vocabulary of the answer "
                                                 "key's one-to-one rule (name_equiv), pinned "
                                                 "by sha256")
    q.add_argument("id")
    q.add_argument("--errata", help="the release's erratum in use")
    q.add_argument("--out", required=True, help="the file to write (never overwritten)")
    q = dsub.add_parser("record-keys", help="write the release's record keys (train and val), "
                                            "the pinned list the Human Feedback seal accepts "
                                            "(MV_FEEDBACK_V1_KEYS)")
    q.add_argument("id")
    q.add_argument("--out", required=True, help="the file to write (never overwritten)")
    q = dsub.add_parser("verify", help="recompute every file and content hash")
    q.add_argument("id")
    q.add_argument("--photos", default="0", help="also re-read N originals (or 'all')")
    q = dsub.add_parser("derive", help="make one derived image from our original, hash-checked")
    q.add_argument("id")
    q.add_argument("--photo", required=True, help="photo key, e.g. inat:123456")
    q.add_argument("--recipe", required=True)
    q.add_argument("--out", help="write the image here")
    q = dsub.add_parser("diff", help="what changed between two releases")
    q.add_argument("a")
    q.add_argument("b")
    q = dsub.add_parser("public", help="write <id>-cc: CC photos only, no coordinates")
    q.add_argument("id")
    q = dsub.add_parser("show", help="counts and hashes")
    q.add_argument("id")
    q = dsub.add_parser("upload", help="copy the release to s3 research-releases/<id>/ (its "
                                       "kept copy, private part included)")
    q.add_argument("id")
    q = dsub.add_parser("pull", help="download a release's kept copy from s3 (with its "
                                     "private part) and verify it")
    q.add_argument("id")

    p = sub.add_parser("pull-release", help="(server box) download a release, verify it and "
                                            "make it current; then restart the server")
    p.add_argument("--release", help="a release id (default: releases/current.json)")
    p.add_argument("--keep", type=int, default=2, help="releases kept on disk (default 2)")

    sub.add_parser("status", help="counts of records, photos and licenses")

    p = sub.add_parser("name-spellings", help="names written more than one way: those Vision "
                                              "merges and those a person has to decide "
                                              "(read-only)")
    p.add_argument("--json", action="store_true", help="the full list, as JSON")

    p = sub.add_parser("fetch-taxonomy", help="family, order, class and phylum of every genus "
                                              "from iNat, kept in data/taxonomy/ (1 request/s; "
                                              "a re-run resumes)")
    p.add_argument("--refresh", action="store_true", help="ask about every genus again")
    p.add_argument("--older-than", type=float, metavar="DAYS",
                   help="ask again about genera answered more than DAYS ago")
    p.add_argument("--limit", type=int, help="at most this many genera, most records first")

    sub.add_parser("taxonomy", help="what iNat's taxonomy changes, and the genera in doubt "
                                    "(data/reports/taxonomy-doubts.csv; no network)")
    sub.add_parser("guests", help="records whose DNA name is a yeast or parasite of the "
                                  "fungus in the photo, and which are left out (guests.py)")

    p = sub.add_parser("permissions", help="photographers' answers from mycomap.org "
                                           "(needs MV_ORG_BASE_URL and MV_ORG_VISION_KEY)")
    p.add_argument("--sync", action="store_true", help="pull the answers now")
    p.add_argument("--accept-shrink", action="store_true",
                   help="with --sync: take an answer that leaves out people the last good "
                        "list has (refused otherwise: mycomap.org never deletes an answer)")

    p = sub.add_parser("refresh-licenses", help="re-read photo licences from iNat for records "
                                                "last checked long ago (mv serve can do this daily)")
    p.add_argument("--older-than-hours", type=float, default=24)
    p.add_argument("--limit", type=int, help="at most this many records, oldest first")

    p = sub.add_parser("contributors", help="write the contributor list as CSV")
    p.add_argument("--arr-only", action="store_true",
                   help="only people with all-rights-reserved photos")

    p = sub.add_parser("feedback", help="the Human Feedback review queue (feedback.py)")
    fsub = p.add_subparsers(dest="action", required=True)
    q = fsub.add_parser("seed", help="add items from review lists (never duplicates one)")
    q.add_argument("--queue", help="review_queue_seed.tsv (the miss review's rules)")
    q.add_argument("--crosswalk", help="crosswalk_candidates.tsv")
    q.add_argument("--hits", help="finds Vision answered right (record_key, label): the "
                                  "blind sample mixed into model-flagged queues")
    q.add_argument("--twin-locations", help="twins whose copies are over 5 km apart (the "
                                            "Atlas lane's list; no coordinates)")
    q.add_argument("--answer-key-groups", help="labels sharing one answer key (species rank): "
                                               "the paper lead's groups file")
    q.add_argument("--slip-crops", help="the specimen detector's seed file (mv feedback "
                                        "slip-crops): the Recovered labels queue")
    q.add_argument("--priority", help="the Recovered labels priority list (photos of records "
                                      "that would lose every photo; recovered_labels."
                                      "rank_priority): REPLACES the priority tranche; only "
                                      "marks items, after --slip-crops")
    q.add_argument("--logo-crops", help="crops that show only a slip's printed logo "
                                        "(recovered_labels.LOGO_COLUMNS): left out of Vision; "
                                        "REPLACES the list before, only marks crops")
    q.add_argument("--blind-ratio", type=float, default=0.25)
    q.add_argument("--seed", type=int, default=20261018)
    q.add_argument("--store", help="the queue file (default <release root>/state/"
                                   "human-feedback.sqlite on the box, else beside the "
                                   "manifest)")
    q = fsub.add_parser("status", help="open and decided items per type")
    q.add_argument("--store")
    q = fsub.add_parser("seal-check", help="no queue item may name a record first green after "
                                           "the paper's seal (exit 1 if one does, or its date "
                                           "is unknown); run after every re-seed")
    q.add_argument("--store")
    q.add_argument("--v1-keys", help="the pinned v1 record keys (default MV_FEEDBACK_V1_KEYS)")
    q.add_argument("--hold-keys", help="the records held out of every queue (default "
                                       "MV_FEEDBACK_HOLD_KEYS); a held item fails the check")
    q.add_argument("--hold-sha256", help="the hold list's sha256 (default "
                                         "MV_FEEDBACK_HOLD_SHA256); a mismatch holds everything")
    q = fsub.add_parser("load-audit-scores",
                        help="load the photo review's rescoring audit (out-of-fold tagger scores "
                             "per decided photo and tab, photo_audit.py) for the Decided view's "
                             "disagreement sort; changes no item or decision")
    q.add_argument("tsv", help="photo_audit_scores.tsv (the research repo's r12_audit.py)")
    q.add_argument("--expect-sha256", required=True, help="refuse unless the TSV has this sha256")
    q.add_argument("--manifest", help="its manifest (default: the TSV's name with .json)")
    q.add_argument("--dry-run", action="store_true", help="check everything, write nothing")
    q.add_argument("--v1-test-keys", help="the pinned v1-test record keys: rows on them are "
                                          "refused, and rows off v1 train/val may load")
    q.add_argument("--v1-test-sha256", help="that list's sha256 (required with it)")
    q.add_argument("--only-v1", action="store_true",
                   help="without a v1-test list: leave out rows whose record is not v1 train/val "
                        "(default: refuse them)")
    q.add_argument("--v1-keys", help="the pinned v1 record keys (default MV_FEEDBACK_V1_KEYS)")
    q.add_argument("--hold-keys", help="the held records (default MV_FEEDBACK_HOLD_KEYS)")
    q.add_argument("--hold-sha256", help="the hold list's sha256 (default MV_FEEDBACK_HOLD_SHA256)")
    q.add_argument("--store")
    q = fsub.add_parser("seed-nightly-tags",
                        help="(server box) the nightly photo review's catch-up: tag the photos "
                             "of records first green since a day with the served photo-type "
                             "tagger and queue the non-specimen ones, through the paper's seal "
                             "(nightly_review.py); nothing is excluded until a person decides")
    q.add_argument("--since", required=True, help="first green on or after this day, YYYY-MM-DD")
    q.add_argument("--dry-run", action="store_true",
                   help="change nothing: how many it would tag and queue, how many the seal "
                        "refuses, and the CPU time")
    q.add_argument("--limit", type=int, default=3000,
                   help="photos tagged in one run (default 3000, ~2 h of the box's CPU); a "
                        "rerun goes on from where it stopped")
    q.add_argument("--bands", help="bands queued, comma-separated (default "
                                   "MV_NIGHTLY_PHOTO_REVIEW_BANDS, else high,medium,low)")
    q.add_argument("--threads", type=int, default=2,
                   help="CPU threads for the tower (default 2 of the box's 4: the server "
                        "keeps answering)")
    q.add_argument("--store")
    q = fsub.add_parser("export-photo-exclusions",
                        help="the photo decisions people made up to a time, as a TSV the paper "
                             "freezes by sha256 (feedback_export.py); reads a .backup COPY")
    q.add_argument("--store-copy", required=True,
                   help="a copy made with: sqlite3 <store> '.backup <copy>'")
    q.add_argument("--release", required=True, help="research-releases/v1/release.sqlite")
    q.add_argument("--as-of", required=True, help="UTC cut-off, e.g. 2026-11-14T23:59:59Z")
    q.add_argument("--key-file", required=True,
                   help="the HMAC key for reviewer pseudonyms (kept private, never exported)")
    q.add_argument("--out", required=True, help="the TSV to write (and <out>.summary.json)")
    q.add_argument("--expect-key-fingerprint",
                   help="refuse unless HMAC(key, 'mycomap-e34') is this (the paper's pinned value)")
    q.add_argument("--mode", required=True, choices=("paper", "serving"),
                   help="required, no default (the paper coordinator's ruling of 15 Nov 2026): "
                        "'paper' for a v1 paper row refuses any decided photo on a v1-test "
                        "record; 'serving' for a served or later model (v2.1, v2.2) includes "
                        "them as v1_split test, counted in the summary")
    q.add_argument("--v1-test-release", required=True,
                   help="research-releases/v1-test/release.sqlite (only its keys are read); "
                        "refused unless it is the test release of --release")
    q.add_argument("--expect-v1-test-sha256",
                   help="refuse unless the v1-test release file has this sha256")
    q.add_argument("--hold-keys", help="the records held out of every queue (default "
                                       "MV_FEEDBACK_HOLD_KEYS); needed in both modes (an empty "
                                       "list, pinned, once none is held); a decided photo on "
                                       "one refuses the export")
    q.add_argument("--hold-sha256", help="the hold list's sha256 (default "
                                         "MV_FEEDBACK_HOLD_SHA256); needed; a mismatch refuses "
                                         "the export")
    q = fsub.add_parser("export-photo-crops",
                        help="the specimen crops Recovered labels kept up to a time, as a TSV a "
                             "declared crop arm pins by sha256 (feedback_export.export_crops); "
                             "reads a .backup COPY. Never part of the exclusion export")
    q.add_argument("--store-copy", required=True,
                   help="a copy made with: sqlite3 <store> '.backup <copy>'")
    q.add_argument("--release", required=True, help="research-releases/v1/release.sqlite")
    q.add_argument("--as-of", required=True, help="UTC cut-off, e.g. 2026-11-14T23:59:59Z")
    q.add_argument("--key-file", required=True, help="the HMAC key for reviewer pseudonyms")
    q.add_argument("--out", required=True, help="the TSV to write (and <out>.summary.json)")
    q.add_argument("--expect-key-fingerprint",
                   help="refuse unless HMAC(key, 'mycomap-e34') is this (the paper's pinned value)")
    q = fsub.add_parser("logo-crops",
                        help="list the crops in use that show only a slip's printed logo, by "
                             "fingerprint (logo_crops.py): the file for `seed --logo-crops`")
    q.add_argument("--known", required=True, help="the logo list so far (it is kept whole)")
    q.add_argument("--backbone", required=True, help="the served model's name")
    q.add_argument("--embeddings", required=True, help="that model's folder of shards")
    q.add_argument("--threshold", type=float, default=0.55)
    q.add_argument("--out", required=True)
    q = fsub.add_parser("slip-crops",
                        help="(a GPU machine) the specimen detector on photos people left out as "
                             "field slips, from a store COPY: writes the seed file for "
                             "`seed --slip-crops` (slipcrop.py; needs transformers)")
    q.add_argument("--store-copy", required=True,
                   help="a copy made with: sqlite3 <store> '.backup <copy>'")
    q.add_argument("--release", required=True,
                   help="research-releases/v1/release.sqlite: only its train and val records' "
                        "photos are read, never a v1-test record's")
    q.add_argument("--tranche", default="high",
                   help="comma-separated: high (p >= 0.6), medium, low, rule (default high: "
                        "Steve, 2026-10-26)")
    q.add_argument("--out", required=True, help="the seed TSV, appended to (a rerun resumes)")
    q.add_argument("--photos", help="only these photos: a file with a photo_key column (the "
                                    "priority list) or one photo key a line")
    q.add_argument("--limit", type=int, help="at most this many photos this run")
    q.add_argument("--device", default="cuda", choices=("cuda", "cpu"))
    q.add_argument("--threads", type=int, help="CPU threads (cpu only)")
    q.add_argument("--grow", type=float,
                   help="also keep a weaker specimen box (score >= this, e.g. 0.03) that overlaps a "
                        "kept one and is at most 3x its area: a cap scored low beside its stem "
                        "(off by default; 27 Oct trial: 13 of 121 crops changed, ~4 better, 1-2 "
                        "worse)")
    q.add_argument("--gpu-memory-gb", type=float, default=2.0,
                   help="cap this process's share of the GPU (default 2.0: SAM at 1024 px "
                        "needs a bit over 1.5)")

    p = sub.add_parser("holdout", help="records held out for a benchmark: never trained on, "
                                       "indexed, released or added at night (holdouts.py)")
    hsub = p.add_subparsers(dest="action", required=True)
    q = hsub.add_parser("add", help="hold out the ids in a CSV's observation_id column")
    q.add_argument("--benchmark", required=True, help="the frozen set they belong to")
    q.add_argument("--csv", required=True)
    q = hsub.add_parser("release", help="lift a benchmark's exclusion: its records may join "
                                        "training and the reference index (logged)")
    q.add_argument("--benchmark", required=True)
    hsub.add_parser("list", help="held-out records per benchmark, and any the records "
                                 "table holds (should be 0)")

    p = sub.add_parser("heldout", help="held-out benchmarks: freeze, fetch, predict, inat, "
                                       "report (heldout.py)")
    hsub = p.add_subparsers(dest="action", required=True)

    def ids_options(q, subset_help="only the ids in this CSV's observation_id column"):
        q.add_argument("--name", required=True, help="the benchmark, e.g. heldout-2026-10-08")
        q.add_argument("--subset", help=subset_help)
        q.add_argument("--split", choices=["dev", "test"], help="only this split")
        q.add_argument("--limit", type=int, help="at most this many records (in id order)")

    q = hsub.add_parser("freeze", help="store a set, its answer key and split (again on a "
                                       "new snapshot of the same ids: takes the new names)")
    q.add_argument("--name", required=True)
    q.add_argument("--csv", required=True,
                   help="pool.csv (observation_id, com_name = .com's index name, lat, lng, ...)")
    q.add_argument("--titles", help="the .com record titles where they differ from the index "
                                    "name (TSV: record_id, index_name, title): the answer")
    q.add_argument("--links", help="with --titles: linked43.csv (record_id, external_id = the "
                                   "iNat id)")
    q.add_argument("--snapshot", help="the source snapshot CSV, to record its hash")
    q.add_argument("--dev", help="dev.csv: the split to tune and explore on")
    q.add_argument("--test", help="test.csv: the other split (sealed with --holdout)")
    q.add_argument("--split-json", help="split.json: counts and id hashes to check the splits")
    q.add_argument("--expect-sha", help="refuse unless the ids' sha256 starts with this")
    q.add_argument("--holdout", action="store_true",
                   help="a sealed set (the paper's): refuse records Vision has held and hold "
                        "every id out of training and the reference index")
    q.add_argument("--force", action="store_true",
                   help="on a sealed set whose test split was looked at: change test answers "
                        "anyway (logged in heldout_answer_history)")

    q = hsub.add_parser("fetch", help="iNat details and photos (resumable, iNat's limits)")
    ids_options(q)
    q.add_argument("--size", default="large", choices=["small", "medium", "large"])
    q.add_argument("--dest", help="folder or s3://bucket/prefix (default: the benchmark's "
                                  "folder beside the manifest)")
    q.add_argument("--details-only", action="store_true", help="no photos")
    q.add_argument("--refresh", action="store_true", help="read iNat's details again")
    q.add_argument("--max-hours", type=float)
    q.add_argument("--static-day-gb", type=float, default=20,
                   help="day cap for all-rights-reserved photos (see download-photos)")

    q = hsub.add_parser("predict", help="embed the photos and answer with Vision's index")
    ids_options(q)
    q.add_argument("--backbone", required=True, help="e.g. bioclip-2-ft-20261007-165400")
    q.add_argument("--methods", default="nearest,nearest+prior")
    q.add_argument("--place", default="inat", choices=["inat", "org", "none"],
                   help="place given to +prior methods: iNat's public one (default), "
                        ".org's true one, or none")
    q.add_argument("--size", default="large", choices=["small", "medium", "large"])
    q.add_argument("--batch-size", type=int, default=32)
    q.add_argument("--redo", action="store_true", help="answer records answered before")
    q.add_argument("--scores-out", help="also write each record's photo scores (.npz in "
                                        "occtune.save_scored_set's format), e.g. for "
                                        "mv tune-occurrence --scores")
    release_options(q)

    q = hsub.add_parser("inat", help="iNat's computer vision on a named subsample "
                                     "(needs a 24-hour token in data/secrets/inat_jwt.txt)")
    ids_options(q, subset_help="the subsample CSV, e.g. inat-subsample-2000.csv")
    q.add_argument("--size", default="large", choices=["small", "medium", "large"])
    q.add_argument("--cache", help="answer cache folder (default: data/inat_cv_cache)")
    q.add_argument("--redo", action="store_true")

    q = hsub.add_parser("report", help="scores with CIs, paired tests, calibration, "
                                       "breakdowns and the label audit (JSON + CSV)")
    q.add_argument("--name", required=True)
    q.add_argument("--split", default="dev", choices=["dev", "test"],
                   help="dev (default) to tune and explore; on a sealed benchmark test is the "
                        "paper number and every look at it is recorded")
    q.add_argument("--subset", help="only the ids in this CSV")
    q.add_argument("--reference-backbone",
                   help="whose reference index the breakdowns use (default: the newest)")
    q.add_argument("--reference-hash",
                   help="score the answers made against this reference (e.g. the run before "
                        "a relabel; default: each model's newest)")
    q = hsub.add_parser("import-external",
                        help="store an external model's answers (mv external predict's JSONL)")
    q.add_argument("--name", required=True)
    q.add_argument("--backbone", required=True, help="e.g. external:df20-vit-l384")
    q.add_argument("--results", required=True, help="the JSONL mv external predict wrote")
    q.add_argument("--redo", action="store_true", help="replace answers stored before")
    release_options(q)

    p = sub.add_parser("v1-test-count", help="the sealed test's size so far by green day, "
                                             "counts only, manifest read-only; run it on the "
                                             "laptop against a copy of the box's live manifest "
                                             "(v1_test_count.py)",
                       description="The sealed test's size so far, by green day; counts only. "
                                   "Run it on the laptop: copy the box's live manifest (the "
                                   "nightly layer's manifest.sqlite, copied with SQLite's "
                                   "backup) and give the copy with --manifest. The v1 dataset "
                                   "release must be in data/research-releases/v1 here (the box "
                                   "holds none). The manifest is opened read-only and nothing "
                                   "is written.")
    p.add_argument("--manifest", help="the manifest to read: a copy of the box's live manifest "
                                      "(default: this machine's own manifest)")
    p.add_argument("--base", default="v1", help="the base dataset release (default v1)")
    p.add_argument("--no-base", action="store_true",
                   help="no base release on this machine: count by the seal rule alone")
    p.add_argument("--no-check", action="store_true",
                   help="open the base without re-hashing its files")
    p.add_argument("--seal", help="the seal moment (default: MV_PROSPECTIVE_SEAL, else "
                                  "2026-10-12T13:17:51+00:00)")
    p.add_argument("--countries", default=",".join(("US", "CA", "PR")),
                   help="the test scope's countries (default US,CA,PR)")
    p.add_argument("--review", action="append", help="a review list (TSV) the cut will use; "
                                                     "repeatable")
    p.add_argument("--strict-originals", action="store_true",
                   help="the cut's rule: a photo counts only with its original kept here "
                        "(default: a downloaded photo counts, and records without an original "
                        "are reported apart)")
    p.add_argument("--json", action="store_true", help="the count as JSON")

    p = sub.add_parser("paper-attrs", help="per-find attributes for paper-score: distance band "
                                           "and season, from public points (paper_attrs.py)")
    release_options(p)
    p.add_argument("--test", required=True, help="a test release of --release, or 'val'")
    p.add_argument("--out", required=True, help="the TSV to write (paper-score --attrs)")
    p.add_argument("--ecoregions", help="CEC Level I ecoregions shapefile (NA_CEC_Eco_Level1.shp)")
    p.add_argument("--vocab", help="COLUMN=MODEL: yes/no, is the true species one of the "
                                   "published model's classes (e.g. beit_vocab=fungitastic-beit-b384)")
    p.add_argument("--vocab-review", help="the reviewed crosswalk: credited pairs count too")
    p.add_argument("--e31-snapshot", help="E31's identification snapshot (.jsonl.gz, its "
                                          "created_at.tsv beside it): created_at for iNat finds")
    p.add_argument("--rg-as-of", help="with --e31-snapshot: rg_at_inat_export as of this date "
                                      "(iNat CV's training export, read at the cut)")
    p.add_argument("--mo-created", action="store_true",
                   help="created_at for MO finds from MO's public API (cached in data/raw/mo, "
                        "anonymous, paced; read only)")
    p.add_argument("--mo-offline", action="store_true",
                   help="with --mo-created: the cache only, no MO request")

    p = sub.add_parser("paper-score", help="every table of the paper's sealed-test analysis, "
                                           "one command (paper_score.py)")
    release_options(p)
    p.add_argument("--test", required=True,
                   help="a test release of --release (e.g. v1-test), or 'val'")
    p.add_argument("--config", required=True, help="the analysis plan (paper/analysis-v1.json)")
    p.add_argument("--out", help="default: research-results/<release>/paper-score/<test>")
    p.add_argument("--attrs", help="extra per-find attributes (TSV with record_key)")
    p.add_argument("--resume", action="store_true",
                   help="reuse each Vision comparator's checkpoint in --out (predictions/"
                        "<id>.jsonl + .meta.json) when the config, the code and the comparator "
                        "are the ones that scored it; the rest are scored")
    p.add_argument("--freeze-spec", action="store_true",
                   help="print every predictor part by hash (the config's freeze block) "
                        "and stop; scores nothing")
    p.add_argument("--embed-missing", action="store_true",
                   help="embed scored photos a backbone lacks, from copies on this machine")
    p.add_argument("--allow-code", metavar="COMMIT",
                   help="score the sealed test from this commit, not the frozen one: POST HOC")

    p = sub.add_parser("backbone-screen", help="frozen backbones on a release's seeded "
                                               "subset: subset, embed, score "
                                               "(backbone_screen.py)")
    p.add_argument("action", choices=["subset", "embed", "score"])
    release_options(p)
    p.add_argument("--backbones", default="bioclip-2",
                   help="comma list (embed, score)")
    p.add_argument("--methods", default="nearest,species-mean,nearest+mean")
    p.add_argument("--seed", type=int, default=20261013)
    p.add_argument("--reference-records", type=int, default=16000)
    p.add_argument("--cap", type=int, default=50, help="train records per species, at most")
    p.add_argument("--queries", type=int, default=2000, help="val queries per half")
    p.add_argument("--batch-size", type=int, default=16)

    p = sub.add_parser("ood-set", help="build the sealed not-a-fungus test set (oodset.py)")
    release_options(p)
    p.add_argument("--out", required=True)
    p.add_argument("--openimages", help="folder with Open Images V5 train label and image CSVs")
    p.add_argument("--exclude", default="", help="comma list of earlier sets' manifests")

    p = sub.add_parser("external", help="published fungi classifiers (DF20, FungiTastic) as "
                                        "outside baselines (replications/fungitastic/)")
    xsub = p.add_subparsers(dest="action", required=True)
    model_help = ("comma list of models (short name, external:<name> or BVRA/<repo>); "
                  "default: all")
    q = xsub.add_parser("run", help="the whole protocol on a dataset release's split, one "
                                    "re-runnable command: labels, coverage, predict, crosswalk, "
                                    "report (under research-results/<release>/external/<split>)")
    release_options(q)
    q.add_argument("--eval", choices=["val", "test"],
                   help="the scored split (default: val for a release, test for a test "
                        "release such as v1-test; anything else is refused)")
    q.add_argument("--model", help=model_help)
    q.add_argument("--batch-size", type=int, default=16)
    q.add_argument("--no-fetch", action="store_true",
                   help="crosswalk from the GBIF cache only (no requests)")
    q.add_argument("--vision-results", nargs="*",
                   help="JSONL of Vision's answers on the same records (same-vocabulary tables)")
    q = xsub.add_parser("labels", help="rebuild each class map from the dataset's metadata CSV")
    q.add_argument("--model", help=model_help)
    q = xsub.add_parser("coverage", help="(read-only) how much of a split and of Vision's North "
                                         "American records each model can name")
    q.add_argument("--name", required=True)
    q.add_argument("--split", default="dev", choices=["dev", "test"])
    q.add_argument("--model", help=model_help)
    q.add_argument("--no-crosswalk", action="store_true", help="exact names only")
    q = xsub.add_parser("crosswalk", help="match every formal name a report compares in GBIF "
                                          "(Backbone and Catalogue of Life; cached, paced; "
                                          "scoring only)")
    q.add_argument("--name", required=True)
    q.add_argument("--split", default="dev", choices=["dev", "test"])
    q.add_argument("--model", help=model_help)
    q.add_argument("--results", nargs="*", help="mv external predict JSONL files")
    q.add_argument("--vision", default="bioclip-2-ft-20261007-165400")
    q.add_argument("--per-second", type=float, default=4.0,
                   help="GBIF requests a second, both checklists together (default 4)")
    q = xsub.add_parser("predict", help="(reads the manifest only) answer a held-out split; "
                                        "writes JSONL for mv heldout import-external")
    ids_options(q)
    q.add_argument("--model", help=model_help)
    q.add_argument("--size", default="large", choices=["small", "medium", "large"])
    q.add_argument("--batch-size", type=int, default=16)
    q.add_argument("--out", help="the JSONL (one model only; default: the benchmark's "
                                 "external/<model>-<split>.jsonl)")
    q = xsub.add_parser("baseline", help="add a model to a saved scoreboard comparison, on the "
                                         "same test records (like inat-baseline)")
    q.add_argument("--comparison", required=True, help="comparison id from mv scoreboard")
    q.add_argument("--model", help=model_help)
    q.add_argument("--batch-size", type=int, default=16)
    q = xsub.add_parser("report", help="(read-only) the protocol tables: coverage, genus and "
                                       "family on all, formal species, same vocabulary")
    q.add_argument("--name", required=True)
    q.add_argument("--split", default="dev", choices=["dev", "test"])
    q.add_argument("--model", help=model_help)
    q.add_argument("--results", nargs="*", help="mv external predict JSONL files (default: "
                                                "only answers imported to the manifest)")
    q.add_argument("--vision", default="bioclip-2-ft-20261007-165400",
                   help="the Vision backbone whose stored answers are compared")
    q.add_argument("--no-reference", action="store_true",
                   help="skip coverage of Vision's North American records")
    q.add_argument("--no-crosswalk", action="store_true",
                   help="exact names only (default: also with the GBIF crosswalk, from its "
                        "cache)")
    q.add_argument("--out", help="where to write the JSON")
    from . import occtune
    occtune.add_commands(sub)       # build-occurrence, tune-occurrence, ...
    from . import e17review
    e17review.add_commands(sub)     # e17 load / export / status / new-token
    from . import color_parts
    color_parts.add_commands(sub)   # color-parts build / export

    args = parser.parse_args(argv)
    if args.command == "e17":                 # its own store and packet only: no manifest
        return e17review.run_cli(args)
    if args.command == "color-parts":         # reads the data folder; its own store
        return color_parts.run_cli(args)
    if args.command == "gpu-worker":          # its own state file only: no manifest
        cmd_gpu_worker(args)
        return 0
    if args.command == "identify-log":        # its own store only: no manifest
        cmd_identify_log(args)
        return 0
    if args.command == "early-answers":       # its own store; the manifest read only
        cmd_early_answers(args)
        return 0
    if args.command == "fetch-synonymy":      # its own state file only: no manifest
        cmd_fetch_synonymy(args)
        return 0
    if args.command == "twin-groups":         # reads only a dataset release
        cmd_twin_groups(args)
        return 0
    if args.command == "dataset":             # never opens the manifest for writing
        cmd_dataset(args)
        return 0
    if args.command == "aws-dataset-build-job":   # the build reads a private copy only
        cmd_aws_dataset_build_job(args)
        return 0
    if args.command == "expert-ids":          # reads a release and iNat; no manifest
        cmd_expert_ids(args)
        return 0
    if args.command == "paper-inat-cv":
        cmd_paper_inat_cv(args)
        return 0
    if args.command == "aws-launch-dhash-index":  # reads the release's kept copy, no manifest
        cmd_aws_launch_dhash_index(args)
        return 0
    if args.command == "experiments-check":   # the private registry only: no manifest
        return cmd_experiments_check(args)
    if args.command == "calibration":         # opens the manifest itself (read-only to look)
        return cmd_calibration(args)
    if args.command == "v1-test-count":       # opens the manifest itself, read-only
        cmd_v1_test_count(args)
        return 0
    if args.command == "pull-release":        # before any release exists: no manifest yet
        cmd_pull_release(None, args)
        return 0
    if config.RELEASE_ROOT and not config.DATA_DIR.is_dir():
        parser.error(f"no release in {config.RELEASE_ROOT} yet: run `mv pull-release` first")
    read_only = {"name-spellings": cmd_name_spellings, "fetch-taxonomy": cmd_fetch_taxonomy,
                 "taxonomy": cmd_taxonomy, "guests": cmd_guests}
    if args.command == "external" and args.action in ("coverage", "crosswalk", "predict", "run",
                                                       "report"):
        read_only["external"] = cmd_external  # these only read the manifest
    if args.command == "paper-score" and not args.embed_missing:
        # It only reads the manifest (the sealed test's photos are embedded in memory), and
        # the paper's manifest (data/manifest-v1-paper.sqlite, pinned by sha256) is a read-
        # only file: opening it for writing would set WAL and change its bytes, or fail.
        # Only --embed-missing writes vectors to the manifest.
        read_only["paper-score"] = cmd_paper_score
    if args.command in read_only:             # the manifest is opened as it is, read-only
        conn = sqlite3.connect(config.MANIFEST_PATH.resolve().as_uri() + "?mode=ro", uri=True)
        read_only[args.command](conn, args)
        return 0
    from . import nightly
    # On the server box with the nightly update on, its layer copy is the live manifest.
    conn = manifest.connect(nightly.served_manifest())
    handler = getattr(args, "occ_handler", None) or {
        "export-records": cmd_export_records,
        "fetch-inat": cmd_fetch_inat,
        "record-sources": cmd_record_sources,
        "fetch-mo": cmd_fetch_mo,
        "mo-image-list": cmd_mo_image_list,
        "import-mo-zip": cmd_import_mo_zip,
        "download-photos": cmd_download_photos,
        "copy-photos": cmd_copy_photos,
        "adopt-benchmark-photos": cmd_adopt_benchmark_photos,
        "aws-launch-downloader": cmd_aws_launch_downloader,
        "aws-pull-manifest": cmd_aws_pull_manifest,
        "aws-policies": cmd_aws_policies,
        "aws-backup": cmd_aws_backup,
        "aws-launch-trainer": cmd_aws_launch_trainer,
        "aws-train-job": cmd_aws_train_job,
        "standard-summary": cmd_standard_summary,
        "fetch-mo-points": cmd_fetch_mo_points,
        "fetch-place-fallback": cmd_fetch_place_fallback,
        "int8-check": cmd_int8_check,
        "export-onnx": cmd_export_onnx,
        "aws-launch-dataset-build": cmd_aws_launch_dataset_build,
        "manifest-freeze": cmd_manifest_freeze,
        "model-sanity": cmd_model_sanity,
        "aws-pull-trainer": cmd_aws_pull_trainer,
        "finetune": cmd_finetune,
        "picek-train": cmd_picek_train,
        "picek-bench": cmd_picek_bench,
        "embed": cmd_embed,
        "archive-embeddings": cmd_archive_embeddings,
        "compare": cmd_compare,
        "screen": cmd_screen,
        "inat-baseline": cmd_inat_baseline,
        "refresh": cmd_refresh,
        "candidates": cmd_candidates,
        "predict-pending": cmd_predict_pending,
        "prospective": cmd_prospective,
        "nightly": cmd_nightly,
        "confused-with": cmd_confused_with,
        "scoreboard": cmd_scoreboard,
        "scoreboard-export": cmd_scoreboard_export,
        "calibrate-sets": cmd_calibrate_sets,
        "scoreboard-import": cmd_scoreboard_import,
        "benchmark-export": cmd_benchmark_export,
        "benchmark-import": cmd_benchmark_import,
        "models": cmd_models,
        "trees": cmd_trees,
        "life": cmd_life,
        "fungus-gate": cmd_fungus_gate,
        "photo-tagger": cmd_photo_tagger,
        "serve": cmd_serve,
        "status": cmd_status,
        "release": cmd_release,
        "twins": cmd_twins,
        "permissions": cmd_permissions,
        "refresh-licenses": cmd_refresh_licenses,
        "contributors": cmd_contributors,
        "feedback": cmd_feedback,
        "holdout": cmd_holdout,
        "heldout": cmd_heldout,
        "paper-attrs": cmd_paper_attrs,
        "paper-score": cmd_paper_score,
        "backbone-screen": cmd_backbone_screen,
        "ood-set": cmd_ood_set,
        "external": cmd_external,
    }[args.command]
    handler(conn, args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
