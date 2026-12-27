# NOVA AI 0.1 — Starter híbrido

Primeiro esqueleto executável da NOVA AI: PWA para Safari + API FastAPI.

## O que já funciona
- Interface de chat responsiva para iPhone.
- Histórico salvo no navegador (localStorage).
- Backend com endpoint `/api/chat`.
- Modo demonstração sem chave de API.
- Adaptador opcional para provedores compatíveis com a API OpenAI.
- Chaves de API ficam no servidor, nunca no frontend.

## Limitação importante
O modo demonstração não é um modelo inteligente: ele apenas confirma a integração da interface. Para respostas reais, configure um provedor no backend. O NOVA Core 0.1 treinado no Colab ainda é um experimento de previsão de caracteres e não deve ser apresentado como assistente conversacional.

## Executar o backend
Requer Python 3.10+.

```bash
cd backend
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
uvicorn app.main:app --reload
```

Abra `http://127.0.0.1:8000/health` para verificar.

Para testar a interface localmente, sirva a pasta `frontend` com `python -m http.server 8080` e abra `http://127.0.0.1:8080`.

Em implantação, configure `API_BASE` em `frontend/app.js` para a URL HTTPS do backend.

## Provedor real (opcional)
Configure no ambiente do backend: `LLM_ENABLED=true`, `LLM_BASE_URL`, `LLM_API_KEY` e `LLM_MODEL`. Confira preços e limites do fornecedor antes de ativar. Não coloque chaves no frontend.

## Próximos passos
Implantar frontend/backend, conectar provedor, criar memória segura, integrar NOVA Core quando estiver apto, adicionar autenticação, limites de uso, testes e monitoramento.

## Segurança
Este starter não inclui autenticação, proteção contra abuso nem banco de dados de produção. Não exponha o backend publicamente antes de adicionar esses controles.
