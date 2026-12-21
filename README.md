# NBA Player Performance Analytics

[![Tests](https://github.com/SavioBarros/NBA-Props/actions/workflows/tests.yml/badge.svg)](https://github.com/SavioBarros/NBA-Props/actions/workflows/tests.yml)

Painel em Python para explorar o desempenho de jogadores da NBA e comparar projeções de pontos, rebotes e assistências com linhas de referência. A aplicação combina históricos de partidas e cotações, com uma demonstração offline que abre sem conta ou chave de API.

[**Abrir a demonstração no Streamlit**](https://nba-props-analytics.streamlit.app/)

![Captura do painel NBA Player Performance Analytics no modo demonstração](docs/demo-painel.jpg)

## Experimente o painel

Com Python 3.11 ou superior, crie e ative um ambiente virtual, depois execute:

```bash
python -m pip install -r requirements.txt
python -m streamlit run streamlit_app.py
```

A **Demonstração** abre por padrão com jogadores, partidas e cotações simulados. Na barra lateral, escolha **Por jogo** ou **Destaques** e clique em **Aplicar filtros**. Use **Detalhes** para abrir o histórico no próprio cartão do jogador. A seleção de outra linha fecha a anterior. A opção **Ao vivo** consulta a The Odds API e a NBA API. Para ativá-la, copie `.streamlit/secrets.example.toml` para `.streamlit/secrets.toml` e preencha `ODDS_API_KEY`. A variável de ambiente com o mesmo nome também é aceita.

## Como a análise funciona

| Etapa | Implementação |
|---|---|
| Coleta | The Odds API para linhas e preços. `nba_api` para estatísticas por partida. |
| Integração | Normalização e correspondência aproximada de nomes com RapidFuzz para associar as fontes. |
| Projeção | Média e dispersão ponderadas entre a forma recente e a temporada anterior. A janela e o peso são ajustáveis. |
| Probabilidades | Aproximação normal com correção de continuidade para contagens. Linhas inteiras separam a probabilidade de devolução. |
| Histórico | Comparação de janelas L5, L10 e L15, de temporadas e de jogos contra o adversário identificado. |
| Visualização | Streamlit, Pandas e Plotly, com exportação das tabelas em CSV e JSON. |

A classificação de uma a cinco estrelas combina a diferença para a probabilidade implícita na cotação e a probabilidade estimada pelo modelo. O estado do modelo é reutilizado no detalhe. A cotação mais alta é escolhida por lado, e a referência sem margem é calculada com o par Over/Under da casa correspondente. As cotações têm cache de 5 minutos, os históricos ao vivo são agrupados por temporada e têm cache de 30 minutos, e os tempos de coleta e análise aparecem no painel.

Se a NBA API estiver indisponível, o painel busca o arquivo público de partidas e informa a data do último registro de cada temporada. O botão de atualização recarrega as cotações e reaproveita os históricos em cache. O filtro **Value mínimo (p.p.)** começa em 5 pontos percentuais. O painel indica separadamente quando faltam históricos para projetar as linhas e quando o filtro elimina as projeções calculadas.

## Estrutura do código

| Caminho | Responsabilidade |
|---|---|
| `app/` | Interface Streamlit, filtros, gráficos e exportações. |
| `src/data/` | Integração com APIs, cache, dados de demonstração e histórico em SQLite. |
| `src/features/` | Séries históricas, janelas recentes, acertos e confrontos diretos. |
| `src/models/` | Projeção, probabilidades, comparação de linhas e rating. |
| `notebooks/` e `tests/` | Análise reproduzível e testes automatizados. |

## Backtest cronológico de pontos

O backtest compara a **média dos últimos N jogos** com a **projeção ponderada**. Para cada jogo, ambos os métodos usam apenas partidas anteriores àquela data. A linha simulada usada na avaliação probabilística é o inteiro abaixo da média recente, mais 0,5. As duas projeções usam a mesma linha e a mesma amostra. O relatório inclui MAE, RMSE, Brier score e curva de calibração.

```bash
python -m nba_props_backtest --demo
python -m nba_history --archive-seasons 2024-25 2025-26 --revision 7339613e45d1bfcb4c98276e764a8b68bea04e30
python -m nba_props_backtest
```

A primeira linha exercita o fluxo com dados simulados. As duas seguintes reproduzem a avaliação com as temporadas regulares 2024–25 e 2025–26 do [arquivo cbratkovics/nba-game-logs](https://huggingface.co/datasets/cbratkovics/nba-game-logs), derivado de dados da NBA. A coleta grava uma linha por jogador e partida no SQLite. Também é possível consultar a NBA API com `--seasons` ou importar arquivos locais com `--parquet` e `--csv`. Para CSV, use as colunas `PLAYER_ID`, `GAME_ID`, `SEASON`, `GAME_DATE` e `PTS`.

O resultado fica em `reports/backtest/`, com previsões, métricas, dados de calibração e um gráfico interativo em `resultado.html`. O notebook [01_backtest.ipynb](notebooks/01_backtest.ipynb) permite inspecionar o mesmo fluxo.

### Resultado com partidas reais

![Comparação do erro das projeções de pontos no backtest](docs/backtest-pontos.png)

O backtest avaliou **15.815 observações de jogador por partida**, de 374 jogadores, entre 18/11/2025 e 12/04/2026. Cada jogador precisava ter pelo menos 15 jogos anteriores na temporada atual e 15 na anterior. A projeção ponderada atribuiu 65% de peso à forma recente.

| Método | MAE | RMSE | Brier |
|---|---:|---:|---:|
| Média dos últimos 15 jogos | 4,810 | 6,252 | 0,2497 |
| Projeção ponderada | 4,859 | 6,291 | 0,2524 |

A média recente teve o menor erro nas três métricas. O MAE da projeção ponderada ficou cerca de 1% acima do baseline. O Brier usa a linha simulada descrita acima. O arquivo histórico registra sete partidas ausentes em 2024–25 e exclui jogadores que não entraram em quadra.

## Experimentos de probabilidade e contexto pré-jogo

A comparação mantém as **15.815 previsões de 374 jogadores** da avaliação de pontos. As linhas são simuladas e as projeções usam apenas partidas em datas anteriores. Poisson e binomial negativa compartilham a média do modelo ponderado. A binomial negativa usa a variância estimada e recorre a Poisson quando a variância é igual ou inferior à média, o que ocorreu em **4 de 15.815 previsões (0,025%)**.

Os ajustes de contexto estimam minutos pela média dos 5 jogos anteriores e combinam essa estimativa com os pontos por minuto dos últimos 15 jogos. O ritmo usa posses estimadas do box score, normalizadas por 48 minutos. A defesa usa os pontos cedidos por 100 posses estimadas. Os indicadores das equipes usam até 10 jogos anteriores e a referência defensiva da liga usa até 10 datas anteriores. As variantes de contexto usam a mesma dispersão do modelo ponderado.

![Resultados dos experimentos com distribuições discretas e contexto pré-jogo](docs/experimentos-fase4.png)

| Método | MAE | RMSE | Brier |
|---|---:|---:|---:|
| Média L15 | 4,8095 | 6,2517 | 0,24966 |
| Ponderada · normal | 4,8588 | 6,2913 | 0,25245 |
| Ponderada · Poisson | 4,8588 | 6,2913 | 0,26746 |
| Ponderada · binomial negativa | 4,8588 | 6,2913 | 0,25403 |
| Minutos esperados | 4,8094 | 6,2631 | 0,24961 |
| Minutos + ritmo | 4,8071 | 6,2597 | 0,24946 |
| Minutos + ritmo + defesa | 4,8027 | 6,2569 | 0,24931 |

O modelo com minutos, ritmo e defesa teve o menor MAE e Brier nesta amostra. O ganho em MAE foi de **0,0069 ponto (0,14%)** frente à média L15. A média L15 teve RMSE menor. Entre as distribuições da projeção ponderada, a normal teve o menor Brier. A diferença é pequena e a comparação usa uma única temporada de avaliação.

Consulte o [notebook de experimentos](notebooks/02_experimentos.ipynb) ou rode:

```bash
python -m src.models.experiments --archive-seasons 2024-25 2025-26 --revision 7339613e45d1bfcb4c98276e764a8b68bea04e30
```

O comando gera as previsões, as métricas, a curva de calibração e o gráfico interativo em `reports/experimentos/`. Também aceita `--parquet` para executar com os arquivos locais.

## Testes, Docker e deploy

```bash
python -m pip install -r requirements-dev.txt
python -m pytest -q
docker build -t nba-props .
docker run --rm -p 8501:8501 nba-props
```

A automação do GitHub executa os testes em pushes e pull requests. A atualização semanal consulta o arquivo histórico público e disponibiliza os relatórios como artefatos da execução. No Streamlit Community Cloud, configure a entrada como `streamlit_app.py`. A demo já funciona sem segredos. Para habilitar os dados ao vivo, cadastre `ODDS_API_KEY` nos Secrets do app.

## Limitações

A aproximação atual usa a estatística bruta do jogador. Os ajustes por minutos esperados, ritmo e defesa adversária foram avaliados no backtest de pontos e seguem como experimentos. O confronto direto infere o time do jogador pela última partida disponível, o que pode ficar desatualizado após uma transferência. A calibração com linhas simuladas mede desempenho para o limiar definido no backtest. Ela deve ser reavaliada para linhas históricas de mercado.

Veja o [histórico de mudanças](CHANGELOG.md) e a [licença MIT](LICENSE).
