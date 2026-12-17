# Sentiment Classifier - COPOM

Copia independente do classificador de comunicados. O projeto original foi
preservado; esta pasta pode ser utilizada sem importar `src.config`.

## Arquivos

```text
sentiment_classifier/
  sentiment_classifier.py             Codigo e prompts do classificador
  config.py                           Caminhos locais e variaveis de ambiente
  requirements.txt                    Dependencias obrigatorias
  .env.example                        Modelo sem credenciais ou URLs internas
  input/
    comunicados.json                  Comunicados usados como entrada
  cache/
    sentence_annotations.json         Anotacoes por sentenca
    structural_analysis.json          Guidance e incerteza
  output/
    pesos_hawk_dove.json               Pesos lexicos
    scores_comunicados.json            Scores por data
    hawk_dove_history.png              Grafico historico
```

Os JSONs incluidos sao copias dos artefatos existentes, nao uma nova execucao
do modelo. O grafico foi gerado localmente a partir dos scores ja existentes,
sem chamadas a API. Os caches permitem o processamento incremental. O indice
FAISS e opcional e nao esta incluido.

## Execucao

Requer Python 3.10 ou superior. A partir desta pasta:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python sentiment_classifier.py --help
```

Para executar com o servico de LLM, crie um `.env` local a partir de
`.env.example` e preencha as credenciais e a URL de um servico EVA autorizado.
O contrato de API foi preservado; nao se trata de um cliente generico de LLM.
Apenas o `.env` desta pasta e carregado, sem procurar arquivos nas pastas acima.
Variaveis ja definidas no ambiente tambem sao aceitas.

```powershell
python sentiment_classifier.py
python sentiment_classifier.py --force
```

`--force` ignora os caches e solicita novas classificacoes. As chamadas enviam
os textos ao servico configurado e podem ter custo. A execucao incremental
preserva o comportamento original de exigir configuracao de API mesmo com cache.

Para gerar o indice FAISS, instale tambem as dependencias opcionais e configure
`LLM_BUS_API_KEY` e `EMB_BASE_URL` para um servico de embeddings autorizado:

```powershell
python -m pip install langchain-community langchain-openai faiss-cpu
python sentiment_classifier.py --faiss
```

## Seguranca

- Nao foram incluidos o `.env` original, chaves, identificadores de usuario,
  URLs internas, logs nem historico Git do projeto.
- As configuracoes de servico sao lidas do ambiente, sem enderecos privados
  embutidos no codigo desta copia.
- O `.gitignore` exclui credenciais locais, certificados, logs e indices FAISS.
  Ele nao protege uma copia manual ou um ZIP e nao remove arquivos ja rastreados.
- Ao compartilhar, exclua qualquer `.env`, ambiente virtual, indice ou outro
  arquivo privado que tenha sido adicionado depois da criacao desta pasta.
- Os caches contem respostas de LLM: revise novos artefatos antes de publica-los.