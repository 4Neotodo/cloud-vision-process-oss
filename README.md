# Cloud Vision Process

> v0.1.0 | by Aper

批量为摄影图片生成便于检索的文件名及中文配文。先调用 Google Cloud Vision 识别地标，必要时补充标签，再交给 Gemini CLI 生成严格 JSON（标题、配文），并生成 Excel 清单。默认将处理结果复制到输出目录；只有显式选择原地模式才改变原文件名。

## 使用环境

Python 3.13（本次验证版本），自行安装 Gemini CLI，拥有可用的 Google Cloud Vision 账户与权限。创建独立虚拟环境，安装依赖：

```sh
python -m venv .venv
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate
python -m pip install -r requirements.txt
python process_images.py --help
```

激活虚拟环境后，在自己的本地环境配置 `GOOGLE_APPLICATION_CREDENTIALS`（服务账号文件路径）以及 Gemini CLI 登录；可从 `.env.example` 复制配置。不要将凭据上传仓库。各服务计费及可用性由你自己的账号和供应商决定，项目不提供任何服务额度。

## 使用

先将非敏感样例放入 `./input` 并指定独立输出目录：

```sh
python process_images.py ./input --copy-to ./output --docs ./output --max-concurrent 1 --rpm 10
```

输出为重命名副本及 `output.xlsx`。需要额外标签时显式使用 `--labels-on-miss`（可能产生额外调用）。**注意：`--dry-run` 只是不写输出文件，仍会把图片交给 Vision 和 Gemini CLI，可能产生计费，绝不是离线测试。** 不要使用真实私人图片做公开演示。旧版大批量 Gemini CLI 交互模式依赖实际 CLI 兼容性；应先从单张样例验证。

## 离线验证

```sh
python -m unittest discover -s tests -v
```

测试通过 stub 替代 Vision、Gemini，不访问真实服务，不使用真实照片。验证标题清理、目标文件名冲突以及模拟结果写入预览与复制分支。

## 数据与许可

输入图片、地标、标签、配文、日志及 Excel 可能含敏感信息，由使用者自行保管。云端接口会接收图片，请先确认授权和服务条款。此候选不附实际照片、账户配置、业务结果或内部开发记录。本项目代码与本项目拥有权利的模板采用 Apache License 2.0，详见 LICENSE 和 NOTICE。第三方依赖各自保留原许可；再分发包含第三方依赖的构建时，应保留其相应声明。
