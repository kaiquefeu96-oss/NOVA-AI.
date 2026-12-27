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
# macOS/Linux:
source .venv/bin/activate
# Windows:
# .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env
uvicorn app.main:app --reload
```

Abra `http://127.0.0.1:8000/health` para verificar.

Para testar a interface localmente, sirva a pasta `frontend` com um servidor estático:
```bash
cd frontend
python -m http.server 8080
```
Abra `http://127.0.0.1:8080`.

O frontend usa `http://127.0.0.1:8000` como API padrão para desenvolvimento local. Em implantação, configure `API_BASE` em `frontend/app.js` para a URL HTTPS do seu backend.

## Configurar um provedor real (opcional)
Edite `backend/.env`:
- `LLM_BASE_URL`: URL base compatível com OpenAI (por exemplo, endpoint `/v1` do provedor).
- `LLM_API_KEY`: chave privada do provedor.
- `LLM_MODEL`: identificador do modelo.
- `LLM_ENABLED=true`

O backend envia apenas as mensagens necessárias ao provedor configurado. Confira preços, política de dados e limites do fornecedor antes de ativar.

## Próximas entregas
1. Implantar frontend e backend em hospedagem HTTPS.
2. Escolher e conectar um provedor de IA.
3. Criar camada de memória no servidor, com controles de privacidade.
4. Criar adaptador de inferência para o NOVA Core quando ele estiver apto.
5. Adicionar testes automatizados, limites de uso, autenticação e monitoramento.

## Segurança
Este starter não inclui autenticação de usuário, proteção contra abuso, banco de dados de produção ou gestão de segredos de produção. Não exponha o backend publicamente antes de adicionar esses controles.
