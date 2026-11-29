# raven-memory

[English](README.md) · Español · [Documentación técnica](README_TECHNICAL.md)

raven-memory guarda recuerdos de un agente y los recupera teniendo en cuenta sus relaciones, su estado y su antigüedad. Podés probarlo sin una clave de API; en ese modo usa embeddings locales deterministas cuya calidad semántica es limitada.

## Clonar y probar

Necesitás Git y Python 3.10 o posterior.

```bash
git clone https://github.com/annatchijova/raven-memory.git
cd raven-memory
bash install.sh
source .venv/bin/activate
python run_all.py
```

Para abrir la demo local, ejecutá `python run_all.py --demo` y visitá `http://localhost:7860`. Si querés usar embeddings de Qwen Cloud, configurá `DASHSCOPE_API_KEY` antes de iniciarla. La [guía técnica](README_TECHNICAL.md) enlaza arquitectura, límites, pruebas y despliegue.
