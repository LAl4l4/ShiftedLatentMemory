"""打包上传到 Google Drive 的文件夹：代码 zip、本机数据的参考哈希、Colab notebook。写法照搬 BlockParallelLM/colab/pack.py。

  python colab/pack.py            # 输出到 tmp/colab-upload/SLM-colab/
把输出文件夹整个拖进 Google Drive 的 MyDrive/colab-upload/，然后在 Colab 里打开其中的 killtest.ipynb（运行时选 L4）。
数据不上传：notebook 在 Colab 上按 data_prep/source.json 重新下载 PubMed 分片（校验 SHA-256），
用同一个 Qwen tokenizer 重新生成，再和这里带上的本机 metadata 逐个核对 token 哈希。

THRESHOLDS.json 的 locked 不是 true 时拒绝打包：阈值要在跑之前写死。
"""

import argparse
import json
from pathlib import Path
import shutil
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "tmp" / "colab-upload" / "SLM-colab"
CODE_DIRS = ("slm", "data_prep", "colab", "tests")
CODE_FILES = ("requirements.txt", "pytest.ini", "THRESHOLDS.json", "README.md")
SKIP_PARTS = {"__pycache__", ".pytest_cache"}
DRIVE = "/content/drive/MyDrive/colab-upload/SLM-colab"   # 上传后的位置
PIP = "transformers==5.20.1 tokenizers==0.23.3"            # 与本机测试过的版本一致


def code_zip(path):
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        for name in CODE_FILES:
            z.write(ROOT / name, name)
        for top in CODE_DIRS:
            for file in sorted((ROOT / top).rglob("*")):
                rel = file.relative_to(ROOT)
                if file.is_file() and not SKIP_PARTS & set(rel.parts) and file.suffix not in (".pyc", ".pt"):
                    z.write(file, rel.as_posix())


def cell(kind, text):
    lines = text.strip("\n").splitlines(keepends=True)
    if kind == "markdown":
        return {"cell_type": "markdown", "metadata": {}, "source": lines}
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": lines}


def notebook():
    cells = [
        cell("markdown", """
# Shifted Latent Memory：kill-test

冻结 Qwen3-0.6B-Base，第 14 层插 PKM 记忆（N=512²，top-k=32，查询标准化 + 余弦打分 + 冻结的随机 W_q
+ 负载均衡辅助损失，权重 0.1），
PubMed 40M token 训练、2M token 留出评测。
先跑短程：四个记忆组各 500 步，路由闸门检查覆盖率 ≥ 80%、前 1% 条目占比 ≤ 10%；过关后才跑完整长度。
完整长度六组串行：frozen、oracle、shift_strict、shift_rescore、lora、shift_rescore_sum（第 6 组排最后），
最后是 const_bias（N=1 零检索对照）和 report-const。在已经跑完六组的 work 目录上续跑时只会跑这最后两个任务。

运行时选 **L4 GPU**，按顺序运行全部单元。队列可续跑：断线后重新连接、从头再运行一遍即可，已完成的任务会跳过
（正在跑的那一组会从头重跑）。结果在 Drive 的 `MyDrive/colab-upload/SLM-colab/work/killtest/`，
进度在 `work/status.txt`，保留率在 `work/killtest/report.md`。
"""),
        cell("code", """
!nvidia-smi
import torch
print(torch.__version__, torch.cuda.get_device_name(0), "bf16:", torch.cuda.is_bf16_supported())
"""),
        cell("code", """
from google.colab import drive
drive.mount('/content/drive')
"""),
        cell("code", f"""
import os, shutil, zipfile, json
BASE = '{DRIVE}'
CODE = '/content/ShiftedLatentMemory'
DATA = '/content/data'
if os.path.exists(CODE):
    shutil.rmtree(CODE)
zipfile.ZipFile(f'{{BASE}}/code.zip').extractall(CODE)
os.chdir(CODE)
!pip -q install {PIP}
"""),
        cell("code", """
# 阈值存档：第一次启动时把 THRESHOLDS.json 存一份到 Drive；之后代码里的阈值若与存档不同就拒绝继续。
th = json.load(open(f'{CODE}/THRESHOLDS.json'))
assert th['locked'] is True, 'THRESHOLDS.json 还没写死（locked 不是 true）'
os.makedirs(f'{BASE}/work', exist_ok=True)
lock = f'{BASE}/work/THRESHOLDS.locked.json'
if not os.path.exists(lock):
    shutil.copy(f'{CODE}/THRESHOLDS.json', lock)
NUMERIC = ('go', 'mid', 'routing_min_coverage', 'routing_max_top1pct')   # 只核对数值（说明文字、primary 可以改）
old = json.load(open(lock))
assert all(old[k] == th[k] for k in NUMERIC), '阈值与第一次启动时存档的不一致；不要在跑的过程中改阈值'
print('阈值：', {k: th[k] for k in NUMERIC})
"""),
        cell("code", """
# 预先下载固定版本的底座（约 1.2 GB），避免队列里的任务各自下载。
from huggingface_hub import snapshot_download
from slm.model import QWEN, QWEN_REVISION
print(snapshot_download(QWEN, revision=QWEN_REVISION))
"""),
        cell("code", """
# 重新生成数据（/content 每次换运行时都会清空）；下载约 0.75 GB，分词不到一分钟。
if not os.path.exists(f'{DATA}/prepared/metadata.json'):
    !python -m data_prep.download --output {DATA}/raw
    !python -m data_prep.prepare --raw {DATA}/raw --output {DATA}/prepared
# 和本机数据逐个核对哈希；不一致就停下，不要开跑。
ref = json.load(open(f'{BASE}/ref/prepared-metadata.json'))
got = json.load(open(f'{DATA}/prepared/metadata.json'))
assert ref['tokenizer_sha256'] == got['tokenizer_sha256'], 'tokenizer'
for split in ('train', 'eval'):
    a, b = ref['splits'][split]['tokens_sha256'], got['splits'][split]['tokens_sha256']
    assert a == b, (split, a, b)
print('数据与本机一致：', {s: got['splits'][s]['tokens'] for s in ('train', 'eval')})
"""),
        cell("code", """
# 队列在后台运行（不占住这个单元），日志写到 /content/queue.log，进度写到 Drive 的 work/status.txt。
# 一次只跑一个任务：先 pytest（含防泄漏测试），再 bench 量吞吐，然后六组训练和报告。
import subprocess, sys
queue = subprocess.Popen(
    [sys.executable, f'{CODE}/colab/run_queue.py', '--queue', f'{CODE}/colab/queue_killtest.py',
     '--work', '/content/work', '--data', DATA, '--mirror', f'{BASE}/work', '--workers', '1'],
    cwd=CODE, stdout=open('/content/queue.log', 'a'), stderr=subprocess.STDOUT, start_new_session=True)
"""),
        cell("code", """
# bench 跑完后（约 5 分钟）看实测吞吐和每组估计耗时；短程和闸门跑完后（再约 30 分钟）看路由有没有稳住。
for f in ('bench/bench_summary.json', 'short/gate-core.json', 'short/gate-6.json'):
    path = f'/content/work/killtest/{f}'
    print(f, '：', open(path).read()[:3000] if os.path.exists(path) else '还没跑完')
print(''.join(l for l in open('/content/work/logs/killtest__gate-core.log', encoding='utf-8')) if os.path.exists('/content/work/logs/killtest__gate-core.log') else '')
"""),
        cell("code", """
# 进度监视：每 2 分钟刷新；中断这个单元不影响后台队列。
import time, glob
from IPython.display import clear_output
while True:
    clear_output(wait=True)
    print(open(f'{BASE}/work/status.txt').read())
    print(''.join(open('/content/queue.log').readlines()[-4:]))
    for f in sorted(glob.glob('/content/work/logs/killtest__*.log'), key=os.path.getmtime)[-1:]:
        print(os.path.basename(f), ''.join(open(f).readlines()[-3:])[-400:])
    if os.path.exists('/content/work/killtest/report.md'):
        print(open('/content/work/killtest/report.md').read())
    time.sleep(120)
"""),
        cell("code", """
# 后续实验第一步：放开 W_q（--learn-wq）的短程路由闸门（oracle + shift_strict 各 500 步，见 colab/queue_learnwq.py）。
# 可以在 kill-test 队列还在跑时就启动（先中断上面的监视单元）：它会等 killtest/report-const 完成，不抢 GPU。
# 代码解压到单独的目录，不动 kill-test 队列正在用的代码。进度在 Drive 的 work/status-learnwq.txt。
import subprocess, sys
CODE2 = '/content/SLM-learnwq'
if os.path.exists(CODE2):
    shutil.rmtree(CODE2)
zipfile.ZipFile(f'{BASE}/code.zip').extractall(CODE2)
queue2 = subprocess.Popen(
    [sys.executable, f'{CODE2}/colab/run_queue.py', '--queue', f'{CODE2}/colab/queue_learnwq.py',
     '--work', '/content/work', '--data', DATA, '--mirror', f'{BASE}/work', '--workers', '1',
     '--status', 'status-learnwq.txt'],
    cwd=CODE2, stdout=open('/content/queue-learnwq.log', 'a'), stderr=subprocess.STDOUT, start_new_session=True)
"""),
        cell("code", """
# learn-wq 闸门的进度监视：每 2 分钟刷新。结论在 work/learnwq/short/gate.json（"ok"）和闸门日志里。
import time, glob
from IPython.display import clear_output
while True:
    clear_output(wait=True)
    for f in ('status.txt', 'status-learnwq.txt'):
        p = f'{BASE}/work/{f}'
        print(f, '：', open(p).read() if os.path.exists(p) else '还没有')
    for f in sorted(glob.glob('/content/work/logs/learnwq__*.log'), key=os.path.getmtime)[-1:]:
        print(os.path.basename(f), ''.join(open(f).readlines()[-3:])[-600:])
    g = '/content/work/logs/learnwq__gate.log'
    if os.path.exists(g):
        print(open(g, encoding='utf-8').read())
    time.sleep(120)
"""),
    ]
    return {"cells": cells, "metadata": {"accelerator": "GPU", "colab": {"provenance": [], "gpuType": "L4"},
                                         "kernelspec": {"name": "python3", "display_name": "Python 3"}},
            "nbformat": 4, "nbformat_minor": 0}


def notebook_pile():
    """多领域语料（Pile 无版权版）上的 kill-test：frozen / const_bias / oracle / shift_strict，见 colab/queue_pile.py。"""
    base = notebook()["cells"]
    head = [cell("markdown", """
# Shifted Latent Memory：多领域 kill-test（Pile 无版权版）

PubMed 上 const_bias（N=1）拿走了 Oracle 收益的 57%，所以换成 17 个领域混合的语料（领域按原始比例），
50M token 训练、2M token 留出评测。四组：frozen、const_bias、oracle、shift_strict；先跑短程（oracle、strict 各 500 步）
过路由闸门。报告里有按领域拆分的 NLL。

运行时选 **L4 GPU**，按顺序运行全部单元；断线后从头再运行一遍即可续跑。结果在 Drive 的 `work/pile/`，进度在 `work/status-pile.txt`。
"""), *base[1:5]]   # nvidia-smi、挂载 Drive、解压代码、阈值存档
    rest = [
        base[5],          # 预下载底座
        cell("code", """
# 重新生成数据（/content 每次换运行时都会清空）：下载约 0.74 GB（train/00 前 400 MB + 完整 val），切片、分词约 10–20 分钟。
!pip -q install zstandard
if not os.path.exists(f'{DATA}/prepared-pile/metadata.json'):
    !python -m data_prep.pile download --output {DATA}/raw-pile
    !python -m data_prep.pile prepare --raw {DATA}/raw-pile --output {DATA}/prepared-pile
# 和本机数据逐个核对哈希；不一致就停下，不要开跑。
ref = json.load(open(f'{BASE}/ref/prepared-pile-metadata.json'))
got = json.load(open(f'{DATA}/prepared-pile/metadata.json'))
assert ref['tokenizer_sha256'] == got['tokenizer_sha256'], 'tokenizer'
for f_ref, f_got in zip(ref['source']['files'], got['source']['files']):
    assert f_ref['sha256_downloaded'] == f_got['sha256_downloaded'], f_ref['path']
for split in ('train', 'eval'):
    a, b = ref['splits'][split]['tokens_sha256'], got['splits'][split]['tokens_sha256']
    assert a == b, (split, a, b)
print('数据与本机一致：', {s: got['splits'][s]['tokens'] for s in ('train', 'eval')})
"""),
        cell("code", """
# 队列在后台运行，日志 /content/queue-pile.log，进度 Drive 的 work/status-pile.txt。
import subprocess, sys
queue = subprocess.Popen(
    [sys.executable, f'{CODE}/colab/run_queue.py', '--queue', f'{CODE}/colab/queue_pile.py',
     '--work', '/content/work', '--data', DATA, '--mirror', f'{BASE}/work', '--workers', '1',
     '--status', 'status-pile.txt'],
    cwd=CODE, stdout=open('/content/queue-pile.log', 'a'), stderr=subprocess.STDOUT, start_new_session=True)
"""),
        cell("code", """
# 进度监视：每 2 分钟刷新；中断这个单元不影响后台队列。bench 跑完后看每组估计耗时，闸门跑完后看 short/gate.json。
import time, glob
from IPython.display import clear_output
while True:
    clear_output(wait=True)
    print(open(f'{BASE}/work/status-pile.txt').read())
    print(''.join(open('/content/queue-pile.log').readlines()[-4:]))
    for f in ('bench/bench_summary.json', 'short/gate.json'):
        p = f'/content/work/pile/{f}'
        if os.path.exists(p):
            print(f, open(p).read()[:1500])
    for f in sorted(glob.glob('/content/work/logs/pile__*.log'), key=os.path.getmtime)[-1:]:
        print(os.path.basename(f), ''.join(open(f).readlines()[-3:])[-400:])
    if os.path.exists('/content/work/pile/report.md'):
        print(open('/content/work/pile/report.md').read())
    time.sleep(120)
"""),
    ]
    nb = notebook()
    nb["cells"] = head + rest
    return nb


def notebook_scale():
    """扫 N：shift_strict（attn_sink 读出 + 门）在 N = 256²、512²、1024²、2048² × 训练量 {1, 1/4} epoch 下的收益
    （稀疏 Adagrad + bf16 value 表），见 colab/queue_scale.py。
    数据准备和核对单元与 pile.ipynb 相同。"""
    pile = notebook_pile()["cells"]
    head = [cell("markdown", """
# Shifted Latent Memory：扫 N（记忆表大小）

shift_strict 在 N = 256²、512²、1024²、2048² 下相对 frozen 的收益。读出用 attn_sink + 门；value 表用稀疏 RowwiseAdagrad + bf16 存储。
数据与 pile.ipynb 相同（Pile 无版权版，50M / 2M token），评测窗口相同。先 bench 每个 N（量吞吐和显存），再按两个训练量各跑 4 组：
frozen → 1 epoch：512² → 2048² → 1024² → 256² → 1/4 epoch：同样顺序 → scale_report（共 8 组训练；融合 CE + torch.compile，L4 上预计约 9 小时）。

运行时选 **L4 GPU**，按顺序运行全部单元。每组每 1000 步存档到 Drive（`work/ckpt/`，组完成后自动删除；
2048² 一份约 8 GB，**Drive 至少留 20 GB 空间**）。断线后重新连接、从头再运行一遍，未完成的组从最新存档接着跑。
结果在 Drive 的 `work/scale-attn-fast/scale_report.md`，进度在 `work/status-scale-fast.txt`。
"""), *pile[1:-2]]   # nvidia-smi、挂载 Drive、解压代码、阈值存档、预下载底座、数据准备与核对
    rest = [
        cell("code", """
# 队列在后台运行，日志 /content/queue-scale-fast.log，进度 Drive 的 work/status-scale-fast.txt。
import subprocess, sys
queue = subprocess.Popen(
    [sys.executable, f'{CODE}/colab/run_queue.py', '--queue', f'{CODE}/colab/queue_scale.py',
     '--work', '/content/work', '--data', DATA, '--mirror', f'{BASE}/work', '--workers', '1',
     '--status', 'status-scale-fast.txt'],
    cwd=CODE, stdout=open('/content/queue-scale-fast.log', 'a'), stderr=subprocess.STDOUT, start_new_session=True)
"""),
        cell("code", """
# 进度监视：每 2 分钟刷新；中断这个单元不影响后台队列。
import time, glob
from IPython.display import clear_output
while True:
    clear_output(wait=True)
    print(open(f'{BASE}/work/status-scale-fast.txt').read())
    print(''.join(open('/content/queue-scale-fast.log').readlines()[-4:]))
    for f in sorted(glob.glob('/content/work/scale-attn-fast/bench/n*/bench_summary.json')):
        print(f.split('/')[-2], open(f).read()[:400])
    for f in sorted(glob.glob('/content/work/logs/scale-attn-fast__*.log'), key=os.path.getmtime)[-1:]:
        print(os.path.basename(f), ''.join(open(f).readlines()[-3:])[-400:])
    if os.path.exists('/content/work/scale-attn-fast/scale_report.md'):
        print(open('/content/work/scale-attn-fast/scale_report.md').read())
    time.sleep(120)
"""),
    ]
    nb = notebook_pile()
    nb["cells"] = head + rest
    return nb


def notebook_hier():
    """分级 PKM 容量扫描（colab/queue_hier.py，HANDOFF_HIER_SCALE.md）。数据准备和核对单元与 pile.ipynb 相同。"""
    pile = notebook_pile()["cells"]
    head = [cell("markdown", """
# Shifted Latent Memory：分级 PKM 容量扫描（过夜）

同样 381 步（3.12M token）、每次读 32 条：分级表（value = V1 + V8 + … + V_n）从 8² 扩到 256²，NLL 能否持续下降。
顺序：pytest → frozen → bench → ① hier strict 8–256 → ② hier oracle 8–256 → ③ flat strict/oracle 128、256，再 8–64
→ ④ hier strict 固定平均曝光（8²/6 … 256²/6096 步）。共 33 个任务，全部在这张卡上重跑，不混用本机结果。

运行时选 **L4 GPU**，按顺序运行全部单元。每组中途存档到 Drive（`work/ckpt/`，组完成后自动删除）。
断线后重新连接、从头再运行一遍，已完成的组跳过，未完成的组从最新存档接着跑。
结果在 Drive 的 `work/hier-scale/`，进度在 `work/status-hier.txt`。
"""), *pile[1:-2]]   # nvidia-smi、挂载 Drive、解压代码、阈值存档、预下载底座、数据准备与核对
    rest = [
        cell("code", """
# 队列在后台运行，日志 /content/queue-hier.log，进度 Drive 的 work/status-hier.txt。
import subprocess, sys
queue = subprocess.Popen(
    [sys.executable, f'{CODE}/colab/run_queue.py', '--queue', f'{CODE}/colab/queue_hier.py',
     '--work', '/content/work', '--data', DATA, '--mirror', f'{BASE}/work', '--workers', '1',
     '--status', 'status-hier.txt'],
    cwd=CODE, stdout=open('/content/queue-hier.log', 'a'), stderr=subprocess.STDOUT, start_new_session=True)
"""),
        cell("code", """
# 开跑后看一眼硬件（PERF_LESSONS 上云前检查第 3 条）：利用率、功耗、频率、降频原因。等第一个训练组开始后再运行。
!nvidia-smi --query-gpu=utilization.gpu,utilization.memory,power.draw,clocks.sm,memory.used --format=csv
!nvidia-smi -q -d PERFORMANCE | head -30
!top -bn1 | head -15
"""),
        cell("code", """
# 进度监视：每 2 分钟刷新；中断这个单元不影响后台队列。
import time, glob
from IPython.display import clear_output
while True:
    clear_output(wait=True)
    print(open(f'{BASE}/work/status-hier.txt').read())
    print(''.join(open('/content/queue-hier.log').readlines()[-6:]))
    for f in sorted(glob.glob('/content/work/hier-scale/bench/*/bench_summary.json')):
        print(f.split('/')[-2], open(f).read()[:400])
    for f in sorted(glob.glob('/content/work/logs/hier-scale__*.log'), key=os.path.getmtime)[-1:]:
        print(os.path.basename(f), ''.join(open(f).readlines()[-3:])[-400:])
    time.sleep(120)
"""),
    ]
    nb = notebook_pile()
    nb["cells"] = head + rest
    return nb


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--allow-unlocked", action="store_true",
                   help="只用于检查打包流程：阈值没写死也打包（notebook 仍会拒绝启动队列）")
    args = p.parse_args()
    th = json.loads((ROOT / "THRESHOLDS.json").read_text(encoding="utf-8"))
    if th.get("locked") is not True and not args.allow_unlocked:
        sys.exit("THRESHOLDS.json 的 locked 不是 true：先确认阈值（go / mid / 路由过关标准），"
                 "把 locked 改成 true，再打包。")
    meta = ROOT / "data" / "prepared" / "metadata.json"
    if not meta.exists():
        sys.exit("缺少 data/prepared/metadata.json：先在本机跑 data_prep.download 和 data_prep.prepare")
    if OUT.exists():   # 只清空内容、不删文件夹本身：资源管理器开着这个文件夹时 Windows 不让删目录
        for child in OUT.iterdir():
            shutil.rmtree(child) if child.is_dir() else child.unlink()
    (OUT / "ref").mkdir(parents=True)
    code_zip(OUT / "code.zip")
    shutil.copy(meta, OUT / "ref" / "prepared-metadata.json")
    (OUT / "killtest.ipynb").write_text(json.dumps(notebook(), ensure_ascii=False, indent=1), encoding="utf-8")
    pile_meta = ROOT / "data" / "prepared-pile" / "metadata.json"
    if pile_meta.exists():
        shutil.copy(pile_meta, OUT / "ref" / "prepared-pile-metadata.json")
        (OUT / "pile.ipynb").write_text(json.dumps(notebook_pile(), ensure_ascii=False, indent=1), encoding="utf-8")
        (OUT / "scale.ipynb").write_text(json.dumps(notebook_scale(), ensure_ascii=False, indent=1), encoding="utf-8")
        (OUT / "hier.ipynb").write_text(json.dumps(notebook_hier(), ensure_ascii=False, indent=1), encoding="utf-8")
    for file in sorted(OUT.rglob("*")):
        if file.is_file():
            print(f"{file.stat().st_size / 1e6:8.2f} MB  {file.relative_to(OUT.parent)}")


if __name__ == "__main__":
    main()
