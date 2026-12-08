import os
import sys
import json
import datetime

# Garante o carregamento correto independente de onde o script for executado
DIRETORIO_ATUAL = os.path.dirname(os.path.abspath(__file__))
if DIRETORIO_ATUAL not in sys.path:
    sys.path.insert(0, DIRETORIO_ATUAL)

import pandas as pd
import MetaTrader5 as mt5

ARQUIVO_MULTI_CSV = "teste_palpites_multi.csv"
CONFIG_ATIVOS = [
    ("GRUPO_1_EUR_AUD", "EURUSD"),
    ("GRUPO_1_EUR_AUD", "AUDUSD"),
    ("GRUPO_2_JPY_GBP", "USDJPY"),
    ("GRUPO_2_JPY_GBP", "GBPUSD"),
]

FILTRAR_APENAS_HOJE = False
SALVAR_JSON_AUDITORIA = True
CAMINHO_JSON_AUDITORIA = os.path.join(DIRETORIO_ATUAL, "resumo_auditoria.json")


def salvar_resumo_auditoria_json(resumos):
    """Salva o resumo estruturado da auditoria em JSON."""
    payload = {
        "auditado_em": datetime.datetime.now().isoformat(),
        "arquivo_csv": ARQUIVO_MULTI_CSV,
        "resultados": resumos,
    }
    with open(CAMINHO_JSON_AUDITORIA, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)


def _filtrar_df_ativo(df, simbolo, nome_grupo=None, apenas_hoje=False):
    sub = df.copy()
    if "ativo" in sub.columns:
        sub = sub[sub["ativo"].astype(str).str.strip().str.upper() == simbolo.upper()]
    if nome_grupo and "grupo" in sub.columns:
        sub = sub[sub["grupo"].astype(str).str.strip().str.upper() == nome_grupo.upper()]
    if apenas_hoje and "horario_local_brt" in sub.columns:
        hoje_str = datetime.date.today().strftime("%Y-%m-%d")
        sub = sub[sub["horario_local_brt"].astype(str).str.startswith(hoje_str)]
    return sub.reset_index(drop=True)


def auditar_ativo(nome_arquivo_csv, simbolo, nome_grupo=None, apenas_hoje=False):
    """Audita os palpites de um ativo dentro do CSV consolidado contra o MT5."""
    caminho_csv = os.path.join(DIRETORIO_ATUAL, nome_arquivo_csv)

    try:
        df = pd.read_csv(caminho_csv)
    except FileNotFoundError:
        print(f"⚠️ Relatório '{nome_arquivo_csv}' não encontrado em DadosMT5.")
        return 0, 0, 0.0

    if df.empty:
        print(f"⚠️ O relatório '{nome_arquivo_csv}' está vazio.")
        return 0, 0, 0.0

    df = _filtrar_df_ativo(df, simbolo, nome_grupo=nome_grupo, apenas_hoje=apenas_hoje)
    if df.empty:
        print(f"ℹ️ Nenhum palpite encontrado para {simbolo} ({nome_grupo or 'TODOS'}) em '{nome_arquivo_csv}'.")
        return 0, 0, 0.0

    if not mt5.initialize():
        print(f"❌ Erro ao conectar ao MT5 para auditoria. Código: {mt5.last_error()}")
        return 0, 0, 0.0

    rates = mt5.copy_rates_from_pos(simbolo, mt5.TIMEFRAME_M5, 0, 1500)
    mt5.shutdown()

    if rates is None or len(rates) == 0:
        print(f"❌ Falha ao obter cotações do MT5 para {simbolo}.")
        return 0, 0, 0.0

    df_rates = pd.DataFrame(rates)
    df_rates["time_str"] = pd.to_datetime(df_rates["time"], unit="s").dt.strftime("%Y-%m-%d %H:%M:%S")
    dict_precos = df_rates.set_index("time_str")["close"].to_dict()

    banca = 100.0
    payout = 0.85
    risco_por_trade = 0.02
    wins, losses, pendentes = 0, 0, 0

    tag_grupo = f" [{nome_grupo}]" if nome_grupo else ""
    print("\n" + "=" * 75)
    print(f" 📊 AUDITORIA OFICIAL{tag_grupo} - {simbolo} ({nome_arquivo_csv})")
    print("=" * 75)

    for idx, row in df.iterrows():
        horario_previsto = str(row["horario_vela_prevista"]).strip()
        preco_base = float(row["preco_base"])
        sinal = str(row["direcao_prevista"])
        confianca = float(row["confianca"])

        if horario_previsto in dict_precos:
            preco_fechamento = dict_precos[horario_previsto]

            if preco_fechamento == preco_base:
                print(f"➖ Op {idx+1:02d} | Vela: {horario_previsto[-8:]} | EMPATE (0x0) | Saldo: ${banca:.2f}")
                continue

            subiu = preco_fechamento > preco_base
            win = (subiu and "COMPRAR" in sinal) or (not subiu and "VENDER" in sinal)
            valor_investido = banca * risco_por_trade

            if win:
                wins += 1
                lucro = valor_investido * payout
                banca += lucro
                status = f"✅ WIN  (+${lucro:.2f})"
            else:
                losses += 1
                banca -= valor_investido
                status = f"❌ LOSS (-${valor_investido:.2f})"

            print(f"Op {idx+1:02d} | Vela: {horario_previsto[-8:]} | {sinal[:15]:<15} ({confianca:.1f}%) -> {status} | Saldo: ${banca:.2f}")
        else:
            pendentes += 1
            print(f"⏳ Op {idx+1:02d} | Vela: {horario_previsto[-8:]} ainda em andamento ou fora do histórico recente.")

    total = wins + losses
    winrate = (wins / total * 100) if total > 0 else 0.0
    lucro_liquido = banca - 100.0

    print("-" * 75)
    print(f"📌 RESUMO{tag_grupo} {simbolo}:")
    print(f"   • Operações Finalizadas : {total} (Pendentes: {pendentes})")
    print(f"   • Placar                : {wins} WINs / {losses} LOSSes")
    print(f"   • Assertividade Real    : {winrate:.2f}% (Breakeven: 54.05%)")
    print(f"   • Banca Simulada        : $100.00 -> ${banca:.2f} ({lucro_liquido:+.2f}%)")
    print("=" * 75)

    return wins, losses, lucro_liquido


if __name__ == "__main__":
    print("🔍 INICIANDO AUDITORIA DO PREGÃO...")
    resumos = []

    for grupo_nome, simbolo in CONFIG_ATIVOS:
        w, l, roi = auditar_ativo(
            ARQUIVO_MULTI_CSV,
            simbolo,
            nome_grupo=grupo_nome,
            apenas_hoje=FILTRAR_APENAS_HOJE,
        )
        resumos.append({
            "grupo": grupo_nome,
            "simbolo": simbolo,
            "arquivo_csv": ARQUIVO_MULTI_CSV,
            "wins": w,
            "losses": l,
            "roi_pct": round(float(roi), 2),
        })

    if SALVAR_JSON_AUDITORIA:
        salvar_resumo_auditoria_json(resumos)