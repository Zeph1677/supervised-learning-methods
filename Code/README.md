说明

这个目录包含用于并行抓取 EdStem 课程（STAT3006）数据的爬虫脚本。

包含文件
- scraper5.0.py  — 并行多 token 爬虫（会读取 `api_list.txt` 或环境变量 `EDSTEM_API_KEYS`）
- scraper6.0.py  — 单 token 安全爬虫（备份/兼容）
- api_list.txt    — 可选，存放每行一个 API token
- output/         — 脚本运行后会把 JSON 输出写到这里

快速开始（PowerShell）
1. 安装依赖：

```powershell
python -m pip install -r requirements.txt
```

2. 放置 API tokens：
- 推荐：在 `api_list.txt` 中每行放一个 token（脚本会优先使用它）。
- 备选：设置环境变量 `EDSTEM_API_KEYS`（逗号分隔的 tokens）。例如：

```powershell
$env:EDSTEM_API_KEYS = "token1,token2,token3,token4,token5"
```

3. 运行爬虫（使用并行多 token 的 `scraper5.0.py`）：

```powershell
.










如需我再把 `scraper5.0.py` 用 `venv` 打包或增加更详细的日志，请告诉我。- 不要公开或提交你的 API tokens 到公共仓库。- 请尊重服务端请求限制，脚本已内置基础限速与重试策略，但仍可能触发 429。若遇到大量 429，适当降低并发或将 `request_delay` 加大。注意事项- 脚本会在 `output/` 中生成若干 JSON 文件：`course_metadata.json`、`threads.json`、`thread_details.json` 等。输出```un_scraper.ps1