# 医院 RAG 知识库前端

基于 Vue 3 的简洁前端界面，用于测试 RAG 系统。

## 使用方法

### 方式1：直接打开 HTML 文件

直接双击 `index.html` 文件，在浏览器中打开即可使用。

### 方式2：使用本地服务器（推荐）

```bash
# 使用 Python 启动简单的 HTTP 服务器
cd frontend
python -m http.server 8080
```

然后访问 http://localhost:8080

## 功能特性

- 实时查询 RAG 系统
- 显示 AI 回答和来源文档
- 展示文档相似度分数
- 统计信息展示
- 示例问题快速测试
- 响应式设计，支持移动端

## 配置

如果需要修改 API 地址或 API Key，编辑 `index.html` 中的配置：

```javascript
apiUrl: 'http://localhost:8000/api/query',
apiKey: 'sk_hospital_rag_dev_123456'
```

## 注意事项

确保后端 API 服务已启动：

```bash
cd ../backend
python main.py
```
