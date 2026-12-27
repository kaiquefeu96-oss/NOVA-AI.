# NOVA Core — primeiro modelo próprio

Este diretório de trabalho adiciona um pequeno Transformer decoder-only, treinado do zero em nível de caractere. É uma base experimental para pesquisa, não um substituto imediato de um assistente moderno.

## O que foi criado
- `app/nova_core.py`: arquitetura, carregamento de checkpoint e geração de texto.
- `train_nova_core.py`: treinamento a partir de um corpus UTF-8.
- `requirements-training.txt`: PyTorch separado das dependências do servidor.

## Treinar
Use Google Colab ou outro computador/ambiente com PyTorch. O treinamento não roda no Render automaticamente.

1. Prepare um arquivo de texto UTF-8 com exemplos que temos direito de usar. Remova dados pessoais, senhas, chaves e conversas privadas de terceiros.
2. Instale `requirements-training.txt`.
3. Execute:

```bash
python train_nova_core.py --data data/nova_corpus.txt --steps 3000 --output artifacts/nova_core.pt
```

O script separa 90% do texto para treino e 10% para validação e mostra as perdas. Guarde também a origem e a licença dos dados usados.

## Limitações
- O modelo prevê caracteres, não entende o mundo como um LLM moderno.
- Um corpus pequeno pode gerar texto repetitivo ou sem sentido.
- A perda de validação é apenas uma métrica inicial; precisamos de testes de qualidade, factualidade e segurança.
- O checkpoint treinado não é incluído no GitHub e ainda não está conectado ao endpoint de chat.

## Próxima etapa de integração
Depois de treinar e avaliar um checkpoint, adicionaremos um modo nativo opcional ao backend. O Gemini só será desativado quando o NOVA Core demonstrar qualidade suficiente para a função pretendida. Não altere as variáveis do Render nesta etapa.
