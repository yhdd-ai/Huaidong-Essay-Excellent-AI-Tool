import streamlit as st
import requests

API = "http://localhost:8000"

st.set_page_config(page_title="学术论文助手", layout="wide")
st.title("学术论文 AI 助手 — MVP")

# 侧边栏：上传 PDF
with st.sidebar:
    st.header("上传文献")
    user_id = st.text_input("用户 ID", value="demo")
    uploaded = st.file_uploader("选择 PDF", type="pdf")

    if uploaded and st.button("上传并解析"):
        with st.spinner("正在向量化，请稍候..."):
            res = requests.post(
                f"{API}/upload",
                files={"file": (uploaded.name, uploaded.getvalue(), "application/pdf")},
                params={"user_id": user_id}
            )
        if res.ok:
            data = res.json()
            st.success(f"解析完成，共 {data['chunks']} 个文本块")
        else:
            st.error("上传失败：" + res.text)

# 主区域：问答
st.header("文献问答")
question = st.text_area("输入你的问题", placeholder="这篇论文的核心论点是什么？")

if st.button("提问") and question:
    with st.spinner("AI 思考中..."):
        res = requests.post(
            f"{API}/ask",
            json={"question": question, "user_id": user_id}
        )
    if res.ok:
        data = res.json()
        st.markdown("### 回答")
        st.write(data["answer"])

        with st.expander("查看引用来源"):
            for s in data["sources"]:
                st.markdown(f"**第 {s['page']} 页**：{s['snippet']}...")
    else:
        st.error(res.json().get("detail", "请求失败"))