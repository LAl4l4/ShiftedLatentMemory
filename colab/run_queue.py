"""Colab 上的可续跑任务队列：一张 GPU 上并发跑 N 个任务，掉线重启后接着跑。

- 任务表由 --queue 指向的 Python 文件里的 jobs(work, data) 给出（见 colab/queue_killtest.py）。
- 所有任务在本地盘 --work 下运行；任务成功后把它的产物复制到 --mirror（Google Drive），
  复制完再写完成标记 mirror/_done/<任务名>。一个任务"完成" ⇔ 这个标记存在，
  所以复制到一半断线的任务会重跑，不会被当成完成。
- 启动时先把已完成任务的产物从 mirror 拷回 work；被打断的训练目录（clean）会被清掉重跑
  （train.py 不允许写进非空目录）。
- 依赖：deps 是同一队列里的任务名；requires 是别的队列里的任务（{"job": 名字, "copy": [路径]}），
  等它的完成标记出现后，把 copy 里的路径从 mirror 拷到 work 再启动。两个队列可以同时跑。
- 依赖失败的任务不会启动；其余任务照常跑完。
- purge：任务完成（标记写好）后删掉的 mirror 路径，例如它在 Drive 上的中途存档。

用法（kill-test 串行跑，--workers 1）：
  python colab/run_queue.py --queue colab/queue_killtest.py --work /content/work --data /content/data
      --mirror /content/drive/MyDrive/colab-upload/SLM-colab/work --workers 1
照搬自 BlockParallelLM/colab/run_queue.py，逻辑未改。
"""

import argparse
import importlib.util
import inspect
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time


ROOT = Path(__file__).resolve().parents[1]


def load_jobs(path, work, data, mirror=None):
    spec = importlib.util.spec_from_file_location("queue_module", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    # 接受 mirror 参数的任务表可以把中途存档放到 Drive（mirror/ckpt/...），换运行时后能接着跑
    extra = {"mirror": mirror} if "mirror" in inspect.signature(module.jobs).parameters else {}
    jobs = module.jobs(work=work, data=data, **extra)
    names = [job["name"] for job in jobs]
    if len(names) != len(set(names)):
        raise ValueError("任务名重复")
    for job in jobs:
        for dep in job.get("deps", []):
            if dep not in names:
                raise ValueError(f"{job['name']} 依赖未知任务 {dep}")
        for key in ("deps", "copy", "clean", "requires", "purge"):
            job.setdefault(key, [])
    return jobs


def copy_path(src, dst):
    if src.is_dir():
        shutil.copytree(src, dst, dirs_exist_ok=True)
    elif src.exists():
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)


def flat(name):
    return name.replace("/", "__")


def marker(mirror, name):
    return mirror / "_done" / flat(name)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--queue", type=Path, required=True)
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--mirror", type=Path, required=True)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--poll", type=float, default=10.0)
    p.add_argument("--status", default="status.txt", help="mirror 里的进度文件名（两个队列各用一个）")
    p.add_argument("--dry-run", action="store_true", help="只列出每个任务的状态")
    args = p.parse_args()

    work, mirror = args.work.resolve(), args.mirror.resolve()
    jobs = load_jobs(args.queue, work, args.data.resolve(), mirror)
    by_name = {job["name"]: job for job in jobs}
    for d in (work / "logs", mirror / "logs", mirror / "_done"):
        d.mkdir(parents=True, exist_ok=True)

    state = {job["name"]: ("done" if marker(mirror, job["name"]).exists() else "pending") for job in jobs}
    # mirror → work：恢复已完成的产物（后续任务要读它们，例如评委模型）。
    for job in jobs:
        if state[job["name"]] == "done":
            for rel in job["copy"]:
                if not (work / rel).exists():
                    copy_path(mirror / rel, work / rel)
    if args.dry_run:
        for job in jobs:
            print(f"{state[job['name']]:8s} {job['name']}")
        return

    env = dict(os.environ, PYTHONUTF8="1", PYTHONIOENCODING="utf-8")
    running = {}   # name -> (Popen, start time, open files)
    started_at = time.time()

    def write_status():
        counts = {}
        for value in state.values():
            counts[value] = counts.get(value, 0) + 1
        lines = [time.strftime("%Y-%m-%d %H:%M:%S") + "  " + json.dumps(counts)]
        for name, (_, start, _) in running.items():
            lines.append(f"  running {name} ({(time.time() - start) / 60:.1f} min)")
        for name, value in state.items():
            if value in ("failed", "blocked"):
                lines.append(f"  {value} {name}")
        text = "\n".join(lines) + "\n"
        (mirror / args.status).write_text(text, encoding="utf-8")
        return text

    def finish(name, code):
        proc, start, files = running.pop(name)
        for f in files:
            f.close()
        job = by_name[name]
        minutes = (time.time() - start) / 60
        ok = code == 0 and all((work / out).exists() for out in job["outputs"])
        if ok:
            for rel in job["copy"]:
                copy_path(work / rel, mirror / rel)
            ok = all((mirror / out).exists() for out in job["outputs"])
        if ok:
            marker(mirror, name).touch()
            for rel in job["purge"]:   # 完成后不再需要的 mirror 路径（例如中途存档，大表一份几 GB）
                target = mirror / rel
                if target.is_dir():
                    shutil.rmtree(target, ignore_errors=True)
                elif target.exists():
                    target.unlink()
        state[name] = "done" if ok else "failed"
        copy_path(work / "logs" / (flat(name) + ".log"), mirror / "logs" / (flat(name) + ".log"))
        print(f"[{time.strftime('%H:%M:%S')}] {state[name]:6s} {name}  "
              f"exit {code}  {minutes:.1f} min", flush=True)

    def ready(job):
        deps = [state[d] for d in job["deps"]]
        if any(d in ("failed", "blocked") for d in deps):
            return "blocked"
        if not all(d == "done" for d in deps):
            return "wait"
        for req in job["requires"]:
            if not marker(mirror, req["job"]).exists():
                return "wait"
        return "go"

    def launch(job):
        name = job["name"]
        for req in job["requires"]:
            for rel in req.get("copy", []):
                if not (work / rel).exists():
                    copy_path(mirror / rel, work / rel)
        for rel in job["clean"]:   # 被打断的半截目录
            target = work / rel
            if target.exists():
                shutil.rmtree(target)
        log = open(work / "logs" / (flat(name) + ".log"), "w", encoding="utf-8")
        files = [log]
        stdout = log
        if job.get("stdout"):
            target = work / job["stdout"]
            target.parent.mkdir(parents=True, exist_ok=True)
            stdout = open(target, "w", encoding="utf-8")
            files.append(stdout)
        proc = subprocess.Popen([sys.executable, *job["args"]], cwd=ROOT, env=env,
                                stdout=stdout, stderr=log)
        running[name] = (proc, time.time(), files)
        state[name] = "running"
        print(f"[{time.strftime('%H:%M:%S')}] start  {name}", flush=True)

    try:
        while True:
            for name, (proc, _, _) in list(running.items()):
                code = proc.poll()
                if code is not None:
                    finish(name, code)
            for job in jobs:
                name = job["name"]
                if state[name] != "pending":
                    continue
                verdict = ready(job)
                if verdict == "blocked":
                    state[name] = "blocked"
                    print(f"[{time.strftime('%H:%M:%S')}] blocked {name}", flush=True)
                elif verdict == "go" and len(running) < args.workers:
                    launch(job)
            write_status()
            if not running and all(v != "pending" for v in state.values()):
                break
            time.sleep(args.poll)
    except KeyboardInterrupt:
        for name, (proc, _, _) in running.items():
            proc.terminate()
        raise
    print(write_status(), flush=True)
    print(f"queue finished in {(time.time() - started_at) / 3600:.2f} h", flush=True)


if __name__ == "__main__":
    main()
