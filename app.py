import streamlit as st

from rag import answer, retrieve

st.title("Dead by Daylight Assistant")

if question := st.chat_input("Ask about perks and characters"):
    st.chat_message("user").write(question)
    with st.chat_message("assistant"):
        with st.spinner("Searching the knowledge base..."):
            docs = retrieve(question)
        st.write_stream(part.message.content for part in answer(question, docs))
        with st.expander("Retrieved documents"):
            for doc in docs:
                st.text(doc[:500])
