from modelscope.hub.snapshot_download import snapshot_download

# 模型名称（ModelScope 与 Hugging Face 一致）
model_id = "Qwen/Qwen2.5-7B-Instruct"

# 本地存储路径（项目目录下的 models 文件夹）
local_dir = "../models/Qwen2.5-7B-Instruct"  # 注意：脚本在 src 目录下，需用相对路径指向项目根目录的 models

# 开始下载（移除不支持的参数，低版本默认下载真实文件）
snapshot_download(
    model_id=model_id,
    local_dir=local_dir,
    revision="master"  # 下载主分支最新稳定版
)

print(f"模型已完整下载到：{local_dir}")