# 第一次发布到 GitHub

- **仓库名** `llm-compute-allocation`
- **Description** `2026 Huawei Cup Problem F · Reproducible modeling of LLM data quality, scaling laws, and compute-optimal resource allocation.`
- **Topics** `mathematical-modeling`、`scaling-laws`、`large-language-models`、`resource-allocation`、`reproducible-research`

## 网页上传

1. 登录 GitHub，在 [New repository](https://github.com/new) 填写仓库名与简介。可见性按你的发布意愿选择。保持初始化 README、.gitignore 和许可证的选项未选中，项目已自带前两项，许可可在权利人确认后选定。
2. 点击 **Create repository**，在空仓库页面选择 **uploading an existing file**。先把本地 `llm-compute-allocation` 里面的 **整个 `solution` 文件夹**拖进上传区。填写提交说明 `Add analysis code and results`，确认提交。
3. 回到仓库首页，打开 **Add file → Upload files**，拖入项目根目录的 `README.md`、`.gitignore`、`assets`、`data`、`docs`、`paper`、`scripts` 和 `.github`。填写提交说明 `Add project README, paper guide and verification workflow`，确认提交。根目录应直接看到 `README.md` 和 `solution/`。两批上传便于满足网页的 100 个文件上限。[GitHub 网页上传帮助](https://docs.github.com/en/repositories/working-with-files/managing-files/adding-a-file-to-a-repository)
4. 仓库首页右侧 **About** 的设置中填写 Description 和 Topics。如果希望公开仓库的分享链接显示项目图，可在 **Settings → General → Social preview** 上传 `assets/overview.png`。[GitHub 分享预览帮助](https://docs.github.com/en/repositories/managing-your-repositorys-settings-and-features/customizing-your-repository/customizing-your-repositorys-social-media-preview)

直接拖入文件夹可保留目录层级。如果使用下面的 Git 方式，一次推送即可导入整个项目。

## 命令行方式

同样先创建空仓库。在项目目录打开 PowerShell，执行下面的命令。提交前用 `git status --short` 看一下暂存的文件列表。

```powershell
git init -b main
git add .
git status --short
git commit -m "Publish Huawei Cup Problem F analysis"
git remote add origin https://github.com/YOUR-USERNAME/llm-compute-allocation.git
git push -u origin main
```

把 `YOUR-USERNAME` 换成 GitHub 用户名。若 Git 提示缺少提交身份，按提示在当前仓库设置 `git config user.name` 和 `git config user.email`，再执行提交。推送时根据 Git 的认证提示登录。[GitHub 导入本地代码指南](https://docs.github.com/en/migrations/importing-source-code/using-the-command-line-to-import-source-code/adding-locally-hosted-code-to-github)
