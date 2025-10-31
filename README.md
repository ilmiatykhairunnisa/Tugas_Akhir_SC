# Chatbot Rempah Nusantara

Bot interaktif untuk eksplorasi sejarah perdagangan rempah Indonesia menggunakan RAG.

## Quick Start

```bash
# Install
pip install -r requirements.txt

# Ollama (lokal)
ollama pull llama3
ollama serve

# Run
streamlit run rempah_chatbot.py
```

## Fitur

- Multi-LLM: Ollama, GPT, Claude, Gemini
- Jawaban Bahasa Indonesia
- Sumber Wikipedia dengan link
- Riwayat chat persisten + export
- UI responsif

## Konfigurasi

### Lokal (Gratis)
Install Ollama, pilih model di sidebar, done.

### Cloud
1. Dapat API key dari provider (OpenAI/Anthropic/Google)
2. Masukkan di sidebar atau .env
3. Pilih model

## Struktur

```
.
├── rempah_chatbot.py      # Main app
├── requirements.txt       # Dependencies
├── .env                   # API keys (optional)
├── chat_history.json      # Auto-generated
└── faiss_rempah_index/    # Vector store
```

## Tech Stack

- **Framework**: Streamlit, LangChain
- **Embedding**: Sentence Transformers
- **Vector DB**: FAISS
- **LLM**: Ollama/OpenAI/Claude/Gemini
- **Data**: Wikipedia ID

## Troubleshooting

**"Cannot connect to Ollama"**
```bash
ollama serve
```

**"Module not found"**
```bash
pip install -r requirements.txt --upgrade
```

**Reset index**
```bash
rm -rf faiss_rempah_index/
```


## License

MIT