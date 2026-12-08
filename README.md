# RoboTraderCNN — Portfolio

Versão pública e de portfólio do RoboTraderCNN: um sistema de trading com rede neural convolucional (CNN) para o mercado cambial, com MetaTrader 5, roteador de carteira multi-ativo, filtro de notícias e telemetria.

> **Aviso:** projeto educacional, em desenvolvimento ativo. Não é recomendação de investimento e não há garantia de retorno. Os resultados de validação e de simulação estão em andamento e não são publicados aqui.

## O que o sistema faz

- **4 ativos em M5:** EURUSD, GBPUSD, AUDUSD e USDJPY, com horizonte de 6 velas (30 min).
- **Features estacionárias** multi-timeframe (M1 / M5 / M10), níveis institucionais (PDH/PDL, abertura diária, sessão asiática) e contexto macro entre pares.
- **CNN multi-escala** (kernels 3 e 7), com regularização L2, SpatialDropout e label smoothing.
- **Roteador de carteira** (`RoteadorPortfolio`): pisos de confiança por ativo, teto de confiança, ATR Guard, anti-exaustão (RSI e distância da SMA21), quarentena por ativo, cooldown pós-perda e limite diário de perda.
- **Filtro de notícias** (`FiltroNoticias`): bloqueia operações em torno de eventos de alto impacto, com cache local e snapshots semanais.
- **Telemetria e auditoria:** sinais executados e sinais-sombra separados, heartbeat, EV, calibração e near-miss.
- **Treino sem vazamento:** embargo de 6 velas entre treino e validação, peso temporal crescente e scalers ajustados só com o treino (primeiros 80% cronológicos). Modelos, scalers e metadata são salvos por ativo.

## Estrutura

```
DadosMT5/
  ModeloCNN.py            # CNN multi-escala e treino com embargo
  dados.py                # coleta MT5, features e alinhamento multi-timeframe
  RoteadorPortfolio.py    # treino da carteira, roteamento e gestão de risco
  FiltroNoticias.py       # bloqueio por notícias de alto impacto
  RepositorioTelemetria.py
  auditar_telemetria_cnn.py
  auditar_resultados.py
  executar_multi.py       # treino + sessão ao vivo (demo)
  simular_portfolio.py    # backtest em 22 dias de pregão
```

## Como rodar (demo)

1. Instale as dependências: `pip install -r requirements.txt`
2. Instale o MetaTrader 5 e conecte uma conta demo.
3. Rode a simulação: `python DadosMT5/simular_portfolio.py`
4. Rode a sessão ao vivo (demo): `python DadosMT5/executar_multi.py`

O simulador não salva modelos a cada dia (`salvar_modelo=False`); o treino ao vivo salva `.keras`, scalers e `metadata.json` por ativo em `DadosMT5/modelos/`.

## Stack

Python, TensorFlow/Keras, MetaTrader 5, NumPy, pandas, scikit-learn.

## Status

- Fase 1 — correção do horizonte GBPUSD (branch antiga, descartada)
- Fase 2 — vazamento de dados corrigido e modelo salvo (em testes)
- Fase 3 — fuso horário, pisos registrados e backtest auditado (planejado)
- Fase 4 — filtro de notícias fail-closed e limpeza (planejado)

O repositório privado com o desenvolvimento completo, dados e resultados detalhados não é público.

## Licença

MIT — veja `LICENSE`.
