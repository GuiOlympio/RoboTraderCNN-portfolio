import os
import sys
import json
import numpy as np
import pandas as pd
from RepositorioTelemetria import RepositorioTelemetria

DIRETORIO_ATUAL = os.path.dirname(os.path.abspath(__file__))
repo = RepositorioTelemetria(DIRETORIO_ATUAL)

PAYOUT = 0.85
VALOR_ENTRADA_USD = 2.0
BREAKEVEN_WR = (1.0 / (1.0 + PAYOUT)) * 100.0

MAPA_DIAS_SEMANA = {
    0: "1-Segunda",
    1: "2-Terça",
    2: "3-Quarta",
    3: "4-Quinta",
    4: "5-Sexta",
}


def detectar_fonte_automatica():
    fontes = [
        ("LIVE", repo.caminho_live, repo.buscar_historico_live),
        ("BACKTEST", repo.caminho_backtest, repo.buscar_historico_backtest),
        ("OFICIAL", repo.caminho_oficial, repo.buscar_historico_oficial),
    ]

    # Permite forçar via argumento: python auditar_telemetria_cnn.py --live | --backtest | --oficial
    for arg in sys.argv[1:]:
        arg_limpo = arg.replace("-", "").upper()
        for modo, caminho, fn_busca in fontes:
            if arg_limpo == modo:
                return modo, fn_busca(), os.path.basename(caminho)

    # Verifica quais arquivos existem e têm registros, ordenando pelo mais recente
    disponiveis = []
    for modo, caminho, fn_busca in fontes:
        dados = fn_busca()
        if dados:
            mtime = os.path.getmtime(caminho) if os.path.exists(caminho) else 0.0
            disponiveis.append((mtime, modo, dados, os.path.basename(caminho)))

    if not disponiveis:
        return "NENHUM", [], "telemetria_live_cnn.json / telemetria_backtest_cnn.json"

    disponiveis.sort(key=lambda item: item[0], reverse=True)
    _, modo, dados, nome_arquivo = disponiveis[0]
    return modo, dados, nome_arquivo


def preparar_dataframe(dados):
    if not isinstance(dados, list) or not dados:
        return pd.DataFrame()

    df = pd.DataFrame(dados)
    if "status_execucao" not in df.columns:
        df["status_execucao"] = "EXECUTADO"
    else:
        df["status_execucao"] = df["status_execucao"].fillna("EXECUTADO")

    if "timeframe" not in df.columns:
        df["timeframe"] = "M5"
    else:
        df["timeframe"] = df["timeframe"].fillna("M5")

    df["win"] = (df["resultado"].astype(str).str.upper() == "WIN").astype(int)
    df["pnl_calc"] = np.where(df["win"] == 1, VALOR_ENTRADA_USD * PAYOUT, -VALOR_ENTRADA_USD)

    cols_num = (
        "confianca",
        "prob_bruta",
        "atr_ratio",
        "spread_norm",
        "dist_sma21",
        "dist_sma21_m15",
        "dist_sma21_h1",
        "rsi",
        "spread_pontos",
        "tempo_execucao_ms",
        "variacao_pips",
        "variacao_pct",
        "mfe_pct",
        "mae_pct",
        "corpo_pct",
    )
    for col in cols_num:
        df[col] = pd.to_numeric(df.get(col), errors="coerce")

    if "m15_alinhado" in df.columns:
        m15_bool = df["m15_alinhado"].fillna(False).astype(bool)
        df["m15_status"] = np.where(m15_bool, "ALINHADO_M15", "NAO_ALINHADO_M15")
    else:
        m15_bool = pd.Series(False, index=df.index)

    if "h1_alinhado" in df.columns:
        h1_bool = df["h1_alinhado"].fillna(False).astype(bool)
        df["h1_status"] = np.where(h1_bool, "ALINHADO_H1", "NAO_ALINHADO_H1")
        df["confluencia_macro"] = np.select(
            [m15_bool & h1_bool, m15_bool & ~h1_bool, ~m15_bool & h1_bool],
            ["M15 + H1", "SO M15", "SO H1"],
            default="NENHUM (M5 PURO)",
        )

    if "status_noticia" in df.columns:
        df["status_noticia"] = df["status_noticia"].fillna("LIVRE").astype(str)

    if "data_pregao" in df.columns:
        dt_parsed = pd.to_datetime(df["data_pregao"], dayfirst=True, errors="coerce")
        df["dia_semana"] = dt_parsed.dt.weekday.map(MAPA_DIAS_SEMANA)

    return df


def resumir_bloco(titulo, df, col_grupo, ordenar_por="pnl"):
    if col_grupo not in df.columns or df[col_grupo].isna().all():
        return
    print(f"\n--- {titulo} ---")
    agg = df.groupby(col_grupo, observed=False).agg(
        ops=("win", "count"),
        wins=("win", "sum"),
        wr=("win", lambda s: s.mean() * 100.0),
        pnl=("pnl_calc", "sum"),
        ev=("pnl_calc", "mean"),
    ).reset_index()
    agg["losses"] = agg["ops"] - agg["wins"]
    agg = agg[agg["ops"] > 0]
    if ordenar_por in agg.columns:
        agg = agg.sort_values(by=ordenar_por, ascending=False)

    for _, r in agg.iterrows():
        print(
            f" {str(r[col_grupo]):<24} | {int(r['wins']):02d}W/{int(r['losses']):02d}L "
            f"({r['wr']:5.1f}% WR) | PnL: ${r['pnl']:+7.2f} | EV: ${r['ev']:+.3f}/op"
        )


def imprimir_metricas_execucao_e_sombras(df_total, modo):
    tem_sombra = (df_total["status_execucao"] != "EXECUTADO").any()
    tem_spread = df_total["spread_pontos"].notna().any()
    tem_spread_norm = df_total["spread_norm"].notna().any()
    tem_latencia = df_total["tempo_execucao_ms"].notna().any()
    tem_pips = df_total["variacao_pips"].notna().any()

    if not (tem_sombra or tem_spread or tem_spread_norm or tem_latencia or tem_pips):
        return

    titulo_bloco = "TELEMETRIA DE EXECUÇÃO AO VIVO" if modo == "LIVE" else "TELEMETRIA DE EXECUÇÃO & SOMBRAS"
    print(f"\n--- {titulo_bloco} ---")
    for status, grupo in df_total.groupby("status_execucao"):
        w = int(grupo["win"].sum())
        l = len(grupo) - w
        wr = (w / len(grupo)) * 100.0
        pnl = grupo["pnl_calc"].sum()
        ev = grupo["pnl_calc"].mean()
        print(f" Status {status:<18} | {w:02d}W/{l:02d}L ({wr:5.1f}% WR) | PnL: ${pnl:+7.2f} | EV: ${ev:+.3f}/op")

    if tem_spread:
        print(
            f" Spread (pontos MT5)       | Média: {df_total['spread_pontos'].mean():.1f} pts | "
            f"Máx: {df_total['spread_pontos'].max():.0f} pts"
        )
    if tem_spread_norm:
        print(
            f" Spread Normalizado (/ATR) | Média: {df_total['spread_norm'].mean():.4f} | "
            f"P90: {df_total['spread_norm'].quantile(0.90):.4f}"
        )
    if tem_latencia:
        print(
            f" Latência de Decisão       | Média: {df_total['tempo_execucao_ms'].mean():.1f} ms | "
            f"Máx: {df_total['tempo_execucao_ms'].max():.1f} ms"
        )
    if tem_pips:
        df_ref = df_total[df_total["status_execucao"] == "EXECUTADO"]
        if df_ref.empty:
            df_ref = df_total
        wins_df = df_ref[df_ref["win"] == 1]
        loss_df = df_ref[df_ref["win"] == 0]
        med_win = f"{wins_df['variacao_pips'].mean():+.1f}" if not wins_df.empty else "N/A"
        med_loss = f"{loss_df['variacao_pips'].mean():+.1f}" if not loss_df.empty else "N/A"
        print(f" Deslocamento (pips)       | Média WIN: {med_win} pips | Média LOSS: {med_loss} pips")


def imprimir_excursao_e_reversao_tardia(df):
    """Analisa MFE e MAE para identificar trades que estiveram ganhando e viraram LOSS no fim."""
    if not df["mfe_pct"].notna().any():
        return

    print("\n--- EXCURSÃO DE PREÇO (MFE / MAE) & REVERSÃO TARDIA ---")
    wins_df = df[df["win"] == 1]
    loss_df = df[df["win"] == 0]

    if not wins_df.empty:
        print(
            f" WINs ({len(wins_df):02d})                 | MFE Méd: {wins_df['mfe_pct'].mean():+.4f}% | "
            f"MAE Méd (calor): {wins_df['mae_pct'].mean():+.4f}%"
        )
    if not loss_df.empty:
        reversoes = loss_df[loss_df["mfe_pct"] >= 0.03]
        pct_rev = (len(reversoes) / len(loss_df)) * 100.0
        print(
            f" LOSSes ({len(loss_df):02d})               | MFE Méd: {loss_df['mfe_pct'].mean():+.4f}% | "
            f"MAE Méd: {loss_df['mae_pct'].mean():+.4f}%"
        )
        print(
            f" Reversão Tardia (MFE>=0.03%)| {len(reversoes):02d}/{len(loss_df):02d} LOSSes ({pct_rev:.1f}%) "
            f"chegaram a ficar positivos antes do vencimento"
        )
        if not reversoes.empty:
            por_ativo_rev = reversoes["simbolo"].value_counts().to_dict()
            print(f"   ↳ Reversões por Ativo   | {por_ativo_rev}")


def imprimir_calibracao_probabilidade(df):
    """Compara a confiança prevista pela CNN vs o Win Rate real e calcula o Brier Score."""
    if not df["confianca"].notna().any():
        return

    print("\n--- CALIBRAÇÃO DE CONFIANÇA DA CNN (PREVISTO VS REAL) ---")
    bins = [0, 68.0, 71.0, 74.0, 76.5, 100.0]
    labels = ["<=68.0%", "68.0-71.0%", "71.0-74.0%", "74.0-76.5%", ">76.5%"]
    faixas = pd.cut(df["confianca"], bins=bins, labels=labels)

    for faixa, grp in df.groupby(faixas, observed=False):
        if grp.empty:
            continue
        prev_med = grp["confianca"].mean()
        wr_real = grp["win"].mean() * 100.0
        gap = wr_real - prev_med
        pnl = grp["pnl_calc"].sum()
        print(
            f" Faixa {str(faixa):<12} ({len(grp):02d} ops) | Previsto: {prev_med:5.1f}% | "
            f"Real: {wr_real:5.1f}% | Gap: {gap:+5.1f} pp | PnL: ${pnl:+7.2f}"
        )

    if "erro_prob_abs" in df.columns and df["erro_prob_abs"].notna().any():
        brier = float((df["erro_prob_abs"].dropna() ** 2).mean())
        print(f" Brier Score Geral         | {brier:.4f} (quanto menor, melhor calibrada a CNN)")


def imprimir_auditoria_near_miss(df_total):
    df_sombra = df_total[df_total["status_execucao"] != "EXECUTADO"].copy()
    if df_sombra.empty:
        return

    print("\n--- AUDITORIA DE SINAIS BLOQUEADOS / SOMBRAS (CUSTO DE OPORTUNIDADE) ---")
    if "motivo_bloqueio" in df_sombra.columns and df_sombra["motivo_bloqueio"].notna().any():
        df_sombra["motivo_limpo"] = df_sombra["motivo_bloqueio"].fillna("SEM_MOTIVO").str.replace(
            r"\(.*\)", "", regex=True
        ).str.strip()
        for motivo, grp in df_sombra.groupby("motivo_limpo"):
            w = int(grp["win"].sum())
            l = len(grp) - w
            wr = (w / len(grp)) * 100.0
            pnl = grp["pnl_calc"].sum()
            veredito = "FILTRO PROTEGEU" if wr < BREAKEVEN_WR else "FILTRO RÍGIDO"
            print(
                f" {motivo:<26} | {w:02d}W/{l:02d}L ({wr:5.1f}% WR) | "
                f"PnL Sombra: ${pnl:+7.2f} [{veredito}]"
            )

    df_nm = df_sombra[df_sombra["status_execucao"] == "SOMBRA_NEAR_MISS"].copy()
    if df_nm.empty:
        return

    print("\n--- DETALHE SOMBRA_NEAR_MISS POR ATIVO ---")
    for simbolo, grp in df_nm.groupby("simbolo"):
        w = int(grp["win"].sum())
        l = len(grp) - w
        wr = (w / len(grp)) * 100.0
        pnl = grp["pnl_calc"].sum()
        ev = grp["pnl_calc"].mean()
        conf_med = grp["confianca"].mean()
        print(
            f" NearMiss {simbolo:<16} | {w:02d}W/{l:02d}L ({wr:5.1f}% WR) | "
            f"PnL: ${pnl:+7.2f} | EV: ${ev:+.3f}/op | Conf Méd: {conf_med:.1f}%"
        )


def imprimir_resumo_heartbeat(modo):
    if modo != "BACKTEST":
        return
    caminho_hb = os.path.join(DIRETORIO_ATUAL, "heartbeat_backtest_cnn.json")
    if not os.path.exists(caminho_hb):
        return
    try:
        with open(caminho_hb, "r", encoding="utf-8") as f:
            hb_dados = json.load(f)
        if not isinstance(hb_dados, list) or not hb_dados:
            return
    except (json.JSONDecodeError, OSError):
        return

    df_hb = pd.DataFrame(hb_dados)
    total_dias = len(df_hb)
    dias_com_op = int((df_hb["ops_executadas_dia"] > 0).sum())
    dias_sem_op = total_dias - dias_com_op
    velas_med = df_hb["velas_avaliadas_dia"].mean()
    sem_op_df = df_hb[df_hb["ops_executadas_dia"] == 0]
    top_med_sem_op = sem_op_df["maior_confianca_dia"].mean() if not sem_op_df.empty else 0.0

    print("\n--- HEARTBEAT DE PREGÕES (SAÚDE & COBERTURA) ---")
    print(f" Pregões Auditados         | {total_dias} dias ({dias_com_op} com operação / {dias_sem_op} sem entrada)")
    print(f" Velas Avaliadas / Dia     | Média: {velas_med:.1f} velas/pregão")
    if not sem_op_df.empty:
        print(f" Dias Sem Entrada          | Top sinal médio: {top_med_sem_op:.1f}% (barrado pelos filtros)")


if __name__ == "__main__":
    modo, dados_brutos, nome_arquivo = detectar_fonte_automatica()
    df_total = preparar_dataframe(dados_brutos)

    if df_total.empty:
        print(f"\n❌ Nenhum arquivo de telemetria com dados encontrado ({nome_arquivo}).")
        exit()

    df_exec = df_total[df_total["status_execucao"] == "EXECUTADO"].copy()
    apenas_sombra = df_exec.empty
    df = df_total.copy() if apenas_sombra else df_exec
    tag_modo = f"{modo} - APENAS SOMBRA" if apenas_sombra else modo

    w_tot = int(df["win"].sum())
    l_tot = len(df) - w_tot
    wr_tot = (w_tot / len(df)) * 100.0
    pnl_tot = df["pnl_calc"].sum()

    print("=" * 82)
    print(f" 📊 AUDITORIA AUTO [{tag_modo}] — {nome_arquivo} ({len(df)} ops | Breakeven: {BREAKEVEN_WR:.1f}%)")
    print(f" Placar: {w_tot}W/{l_tot}L ({wr_tot:.1f}% WR) | PnL: ${pnl_tot:+.2f} | EV: ${pnl_tot/len(df):+.3f}/op")
    print("=" * 82)

    imprimir_metricas_execucao_e_sombras(df_total, modo)
    imprimir_excursao_e_reversao_tardia(df)
    imprimir_calibracao_probabilidade(df)
    imprimir_auditoria_near_miss(df_total)
    imprimir_resumo_heartbeat(modo)

    if df["timeframe"].nunique() > 1:
        resumir_bloco("POR TIMEFRAME", df, "timeframe")

    resumir_bloco("POR ATIVO", df, "simbolo")
    resumir_bloco("POR REGIME", df, "regime")

    if "confluencia_macro" in df.columns:
        resumir_bloco("POR CONFLUÊNCIA MACRO (M15 + H1)", df, "confluencia_macro")
    elif "m15_status" in df.columns:
        resumir_bloco("POR ALINHAMENTO M15", df, "m15_status")

    if "status_noticia" in df.columns and df["status_noticia"].nunique() > 1:
        resumir_bloco("POR CONTEXTO DE NOTÍCIAS", df, "status_noticia")

    if df["corpo_pct"].notna().any():
        df["faixa_corpo"] = pd.cut(
            df["corpo_pct"] * 100.0,
            bins=[-1, 45.0, 65.0, 101.0],
            labels=["<45% (Pavio)", "45-65% (Moderado)", ">65% (Sólido)"],
        )
        resumir_bloco("POR CORPO DA VELA GATILHO", df, "faixa_corpo", ordenar_por=None)

    if df["spread_norm"].notna().any():
        df["faixa_spread_norm"] = pd.cut(
            df["spread_norm"],
            bins=[-0.01, 0.08, 0.16, 10.0],
            labels=["<=0.08 (Baixo)", "0.08-0.16 (Médio)", ">0.16 (Alto)"],
        )
        resumir_bloco("POR SPREAD NORMALIZADO (/ATR)", df, "faixa_spread_norm", ordenar_por=None)

    resumir_bloco("POR SESSÃO DE MERCADO", df, "sessao_mercado")
    if "dia_semana" in df.columns and df["dia_semana"].notna().any():
        resumir_bloco("POR DIA DA SEMANA", df, "dia_semana", ordenar_por="dia_semana")
    resumir_bloco("POR HORA (BRT)", df, "hora_cheia", ordenar_por="hora_cheia")

    df["faixa_conf"] = pd.cut(df["confianca"], bins=[0, 66, 72, 76.5, 100], labels=["<=66%", "66-72%", "72-76.5%", ">76.5%"])
    resumir_bloco("POR CONFIANÇA", df, "faixa_conf", ordenar_por=None)

    print("\n--- TESTE DE CORTES (WHAT-IF) ---")
    filtros = [
        ("RSI 30..70", df["rsi"].between(30, 70)),
        ("|DistSMA21| <= 0.0012", df["dist_sma21"].abs() <= 0.0012),
        ("Conf <= 76.5%", df["confianca"] <= 76.5),
        ("Combo Atual (RSI + Dist + Conf)", df["rsi"].between(30, 70) & (df["dist_sma21"].abs() <= 0.0012) & (df["confianca"] <= 76.5)),
        ("Apenas Regime DIRECAO", df.get("regime", pd.Series(dtype=str)) == "DIRECAO"),
    ]
    if "m15_alinhado" in df.columns:
        filtros.append(("Apenas M15 Alinhado", df["m15_alinhado"].fillna(False).astype(bool)))
    if "h1_alinhado" in df.columns:
        filtros.append(("Apenas H1 Alinhado", df["h1_alinhado"].fillna(False).astype(bool)))
    if "m15_alinhado" in df.columns and "h1_alinhado" in df.columns:
        filtros.append(("Dupla Macro (M15 + H1)", df["m15_alinhado"].fillna(False).astype(bool) & df["h1_alinhado"].fillna(False).astype(bool)))
    if df["spread_norm"].notna().any():
        filtros.append(("Spread Norm <= 0.16", df["spread_norm"] <= 0.16))
    if df["corpo_pct"].notna().any():
        filtros.append(("Corpo Vela >= 45%", df["corpo_pct"] >= 0.45))

    for nome, mask in filtros:
        sub = df[mask.fillna(False)]
        if sub.empty:
            continue
        w = int(sub["win"].sum())
        l = len(sub) - w
        print(
            f" {nome:<34} | {w:02d}W/{l:02d}L ({w/len(sub)*100:5.1f}%) | "
            f"PnL: ${sub['pnl_calc'].sum():+7.2f} (Delta: ${sub['pnl_calc'].sum() - pnl_tot:+6.2f})"
        )