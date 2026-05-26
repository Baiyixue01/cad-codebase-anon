from pathlib import Path
import re

# 输入目录
GT_DIR = Path("/path/to/project/jepa-cad-stage2-train/stage2_code_decoder/outputs/embeddings/gt")

# 输出 txt
OUT_TXT = Path("/path/to/project/jepa-cad-stage2-train/stage2_code_decoder/outputs/embeddings/gt_file_list.txt")

# 匹配类似：00002_index_1_step1.npy
pattern = re.compile(r"^(?P<group>.+)_(?P<step>step\d+)\.npy$")


def step_sort_key(item: str):
    """
    用于排序：
    00002_index_1/step1
    00002_index_1/step2
    ...
    """
    group, step = item.split("/")
    step_num = int(step.replace("step", ""))
    return group, step_num


records = []
bad_files = []

for npy_path in GT_DIR.glob("*.npy"):
    filename = npy_path.name
    match = pattern.match(filename)

    if match is None:
        bad_files.append(filename)
        continue

    group = match.group("group")
    step = match.group("step")

    records.append(f"{group}/{step}")

records = sorted(records, key=step_sort_key)

with OUT_TXT.open("w", encoding="utf-8") as f:
    for item in records:
        f.write(item + "\n")

print(f"完成统计：{len(records)} 个文件")
print(f"输出文件：{OUT_TXT}")

if bad_files:
    print(f"有 {len(bad_files)} 个文件名未匹配规则，例如：")
    for name in bad_files[:10]:
        print(name)