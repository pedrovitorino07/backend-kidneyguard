# KidneyGuard — MVP de Triagem de Doença Renal Crônica (DRC)

## Links do Projeto

- **Notebook (Google Colab):** [Abrir no Colab](https://colab.research.google.com/drive/1vGVvVcwqTSFj05nwpeWS97BuFR7zHRSk?usp=sharing)
- **Notebook (arquivo no repositório):** [notebook/KidneyGuard.ipynb](https://github.com/pedrovitorino07/backend-kidneyguard/blob/master/notebook/KidneyGuard.ipynb)
- **Front-end:** https://github.com/pedrovitorino07/frontend-kidneyguard

Projeto acadêmico de **Machine Learning + Aplicação Full Stack** para triagem inicial de risco de Doença Renal Crônica (DRC), combinando classificação binária em `scikit-learn`, API em **FastAPI**, interface web em **HTML/CSS/JS** e testes automatizados com **PyTest**.

> **Aviso importante:** Esta aplicação tem finalidade exclusivamente acadêmica, informativa e de triagem inicial. Não substitui avaliação clínica, exames laboratoriais nem diagnóstico médico.

## Estrutura do Repositório

```text
backend-kidneyguard/
├── notebook/
│   └── KidneyGuard.ipynb              # Treinamento, comparação e exportação do modelo
├── app/
│   ├── main.py                        # Endpoints FastAPI (GET /, POST /avaliar, POST /relatorio-pdf)
│   ├── schemas.py                     # Esquemas de dados
│   ├── pdf_report.py                  # Geração de relatório em PDF (fpdf2)
│   └── logo.png
├── backend/
│   ├── data/kidneyguard_test_dataset.csv
│   └── model/kidneyguard_modelo_drc.joblib
├── tests/
│   └── test_model_performance.py      # Validação de métricas e thresholds com PyTest
├── requirements.txt
└── README.md
```

## Como Executar o Projeto (Windows / PowerShell)

### 1. Back-end (FastAPI) e ambiente Python 3.12

O modelo `.joblib` foi exportado com `scikit-learn==1.6.1`, sendo recomendado o uso de **Python 3.12**:

```powershell
cd backend-kidneyguard
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Para subir a API localmente:

```powershell
uvicorn app.main:app --reload
```

A API ficará disponível em `http://127.0.0.1:8000` (documentação interativa em `http://127.0.0.1:8000/docs`).

### 2. Testes Automatizados com PyTest

Com o `.venv` ativado dentro de `backend-kidneyguard`:

```powershell
pytest -v -s
```

O teste valida o formato das predições e exige que o modelo atinja limites mínimos sensíveis ao desbalanceamento (`F1 Macro >= 0.60`, `Balanced Accuracy >= 0.63` e `Recall da classe 0 >= 0.40`). Caso um novo modelo fique abaixo de qualquer limite, o `pytest` falha e bloqueia sua adoção.

### 3. Front-end

Clone o repositório do front-end (https://github.com/pedrovitorino07/frontend-kidneyguard), abra o `index.html` no navegador (ou sirva a pasta com Live Server / `python -m http.server 5500` dentro dela), mantendo o back-end rodando em `http://127.0.0.1:8000`.

## Limitações Conhecidas do MVP

- **Desbalanceamento de classes:** O dataset público utilizado (_Chronic Kidney Disease_ sintético, 1.659 registros e 54 colunas) possui forte desbalanceamento (~91,9% classe `1` e ~8,1% classe `0`). Por isso, métricas como `F1 Macro` e `Balanced Accuracy` são mais informativas do que a acurácia isolada.
- **Base sintética e questionário parcial:** A base de dados é sintética e o formulário web coleta 13 variáveis principais, enquanto o pipeline completo espera as colunas de entrada do dataset (preenchendo as demais com valores padrão no back-end).
- **Calibração da saída na API:** A interpretação do nível de risco na API combina a saída do modelo (`probabilidade_risco` e `predicao_bruta`) com fatores de risco clínicos informados no questionário para evitar alertas elevados indevidos em perfis sem fatores de risco.

## Segurança da Informação, Privacidade e LGPD

- **Remoção de identificadores e dados sensíveis:** Colunas identificadoras ou administrativas (`PatientID` e `DoctorInCharge`) são descartadas no pipeline de modelagem. Em cenários reais de saúde (dados sensíveis sob a LGPD — Lei nº 13.709/2018), dados pessoais devem passar por anonimização, pseudonimização e minimização antes de qualquer treino ou inferência.
- **Não persistência de dados:** As respostas enviadas pela interface para `/avaliar` são processadas em memória para gerar a resposta e o PDF sob demanda, sem gravação em banco de dados.
- **Configuração de rede e CORS:** O middleware de CORS restringe as origens permitidas (`allow_origins`) em vez de liberar credenciais amplamente. Em produção, recomenda-se uso obrigatório de `HTTPS`, validação rigorosa de entradas (Pydantic) e controle de acesso/segredos via variáveis de ambiente.
