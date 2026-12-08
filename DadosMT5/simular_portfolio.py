import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

import json
import time
import random
import datetime
import numpy as np
import pandas as pd
import MetaTrader5 as mt5
from RoteadorPortfolio import RoteadorPortfolio

# =====================================================================
# ⚙️ CONFIGURAÇÕES DO BACKTEST DE PORTFÓLIO ÚNICO (4 ATIVOS + MACRO)
# =====================================================================
MODO_TIMEFRAME = "M5"
DIAS_UTEIS_SIMULAR = 22
NUM_VELAS_TREINO = 12000
MIN_VELAS_TREINO = 7500
HORIZONTE_VELAS = 6
MINUTOS_EXPIRACAO = 5 * HORIZONTE_VELAS

OFFSET_SERVIDOR_MT5 = datetime.timedelta(hours=5)
HORA_CORTE_TREINO_BRT = datetime.time(8, 30, 0)
HORA_INICIO_OPS_BRT = datetime.time(9, 0, 0)
HORA_FIM_OPS_BRT = datetime.time(15, 30, 0)

# Filtro de regime de alta volatilidade / liquidez
FILTRAR_ALTA_VOLATILIDADE_ENTRADA = True
HORAS_ALTA_LIQUIDEZ_BRT = (9, 10, 11, 12, 14, 15)
HORAS_BLOQUEADAS_BRT = (13,)
ATR_RATIO_MIN_ALTA_VOL = 0.85

# Filtros anti-exaustão calibrados pela telemetria
FILTRAR_EXAUSTAO_ENTRADA = True
RSI_MIN_ENTRADA = 30.0
RSI_MAX_ENTRADA = 70.0
DIST_SMA21_MAX_ABS = 0.0012
CONFIANCA_MAX_TETO = 76.5

# Penalidade de piso e hierarquia M1 + M5 + M15 (H1 apenas telemetria)
BONUS_PISO_REGIME_MODERADO_PCT = 3.0
BONUS_PISO_REGIME_LATERAL_PCT = 5.0
EXIGIR_ALINHAMENTO_M15_NO_MODERADO = True
BLOQUEAR_CONTRA_TENDENCIA_FORTE_H1 = False

# =====================================================================
# 🧪 MÓDULOS EXPERIMENTAIS — FASE 1 (LABORATÓRIO M5 & SCHEMA BD)
# =====================================================================
GRAVAR_SOMBRA_NEAR_MISS = True
CONFIANCA_MIN_NEAR_MISS = 64.0

FILTRAR_CORPO_PAVIO_GATILHO = False
CORPO_MIN_PCT_GATILHO = 0.45

LIMIAR_COMPRA_BASE = 0.680
LIMIAR_VENDA_BASE = 0.320

BANCA_INICIAL = 100.0
LOSS_MAXIMO_DIA_USD = 10.0
VALOR_ENTRADA_FIXO_USD = 2.0
PAYOUT = 0.85

QTD_ENTRADAS_SORTEADAS_DIA = 5
MAX_FALSAS_ENTRADAS_NAS_5 = 4

MAX_ENTRADAS_DIA_TETO = 10
MAX_LOSSES_ABSOLUTOS_DIA = 4
MAX_LOSSES_SEGUIDOS_ATIVO = 2
PENALIDADE_LOSS_ATIVO = 2.5
ESCALONAMENTO_LOSS_DIA = 1.5
COOLDOWN_POS_LOSS_MIN = 15

ATIVAR_NOTICIAS = True
NOTICIAS_ANTES_MIN = 30
NOTICIAS_DEPOIS_MIN = 30
JANELA_POS_VIES_MIN = 45
BLOQUEAR_FERIADOS_NOTICIAS = True
INCLUIR_FERIADOS_OFICIAIS = True
IMPACTOS_BLOQUEADOS_NOTICIAS = ("high", "holiday")
FORCAR_ATUALIZACAO_NOTICIAS = False
ATIVAR_FILTRO_9H = True
BONUS_CONV_9H = 1.0
ATIVAR_FILTRO_FALSAS_ENTRADAS = True
MIN_FALSAS_PARA_CAUTELA = 2
BONUS_CONV_FALSAS_ENTRADAS = 1.0

LIMPAR_TELEMETRIA_ANTES_SIMULAR = True

DIRETORIO_ATUAL = os.path.dirname(os.path.abspath(__file__))
CAMINHO_HISTORICO_NOTICIAS = os.path.join(DIRETORIO_ATUAL, "historico_noticias.csv")
SALVAR_JSON_FALSAS_ENTRADAS = True
CAMINHO_JSON_FALSAS_ENTRADAS = os.path.join(DIRETORIO_ATUAL, "historico_falsas_entradas_backtest.json")
SALVAR_JSON_WINS = True
CAMINHO_JSON_WINS = os.path.join(DIRETORIO_ATUAL, "historico_entradas_win_backtest.json")
SALVAR_JSON_TELEMETRIA_CNN = True
CAMINHO_JSON_TELEMETRIA_CNN = os.path.join(DIRETORIO_ATUAL, "telemetria_backtest_cnn.json")
SALVAR_JSON_HEARTBEAT = True
CAMINHO_JSON_HEARTBEAT = os.path.join(DIRETORIO_ATUAL, "heartbeat_backtest_cnn.json")
SALVAR_CSV_RESUMO_DIARIO = False
CAMINHO_CSV_RESUMO_DIARIO = os.path.join(DIRETORIO_ATUAL, "resumo_backtest_portfolio.csv")

ATIVOS_CARTEIRA = {
    "EURUSD": {
        "usar_macro": True,
        "ancoras": ("GBPUSD", "USDJPY"),
        "limiar_compra": 0.745,
        "limiar_venda": 0.255,
        "horas_bloqueadas": (12, 13),
        "dist_sma21_max": 0.0008,
        "atr_ratio_min": 0.92,
    },
    "AUDUSD": {
        "usar_macro": True,
        "ancoras": ("EURUSD", "USDJPY"),
        "limiar_compra": 0.680,
        "limiar_venda": 0.320,
        "horas_bloqueadas": (13,),
        "dist_sma21_max": 0.0010,
        "atr_ratio_min": 0.85,
    },
    "GBPUSD": {
        "usar_macro": True,
        "ancoras": ("EURUSD", "USDJPY"),
        "limiar_compra": 0.690,
        "limiar_venda": 0.310,
        "horas_bloqueadas": (12, 13),
        "dist_sma21_max": 0.0008,
        "atr_ratio_min": 0.92,
    },
    "USDJPY": {
        "usar_macro": True,
        "ancoras": ("EURUSD", "GBPUSD"),
        "limiar_compra": 0.715,
        "limiar_venda": 0.285,
        "horas_bloqueadas": (13,),
        "dist_sma21_max": 0.0012,
        "atr_ratio_min": 0.85,
    },
}


def formatar_duracao(segundos):
    segundos_int = max(0, int(round(segundos)))
    mins, segs = divmod(segundos_int, 60)
    horas, mins = divmod(mins, 60)
    if horas > 0:
        return f"{horas}h {mins:02d}m {segs:02d}s"
    return f"{mins:02d}m {segs:02d}s"


def limpar_arquivos_telemetria_backtest():
    caminhos = [
        CAMINHO_JSON_FALSAS_ENTRADAS,
        CAMINHO_JSON_WINS,
        CAMINHO_JSON_TELEMETRIA_CNN,
        CAMINHO_JSON_HEARTBEAT,
    ]
    for caminho in caminhos:
        if os.path.exists(caminho):
            try:
                os.remove(caminho)
            except OSError:
                with open(caminho, "w", encoding="utf-8") as f:
                    json.dump([], f)


def classificar_sessao_brt(dt_brt):
    hora = dt_brt.hour if dt_brt is not None else -1
    if 9 <= hora <= 11:
        return "MANHA_LONDRES_NY"
    if 12 <= hora <= 15:
        return "SOBREPOSICAO_NY_TARDE"
    return "FORA_JANELA_PRINCIPAL"


def ponto_pip_ativo(simbolo):
    return 0.01 if "JPY" in str(simbolo).upper() else 0.0001


def _safe_float(val, casas=6):
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return None
    return round(float(val), casas)


def classificar_motivo_erro(direcao, confianca, regime, dt_brt, info_vela, limiar_usado):
    hora = dt_brt.hour if dt_brt is not None else -1
    dist = info_vela.get("dist_sma21", 0.0) or 0.0
    rsi = info_vela.get("rsi", 50.0) or 50.0

    if confianca >= 68.0:
        return "ALTA_CONVICÇÃO_REVERSÃO"
    if confianca < (limiar_usado * 100.0 + 1.5):
        return "LIMIAR_BAIXO_PROXIMIDADE"
    if (direcao == "COMPRAR" and (dist < -0.00020 or rsi > 72)) or (
        direcao == "VENDER" and (dist > 0.00020 or rsi < 28)
    ):
        return "CONTRA_TENDÊNCIA_OU_EXTREMO"
    if 9 <= hora <= 11:
        return "JANELA_MANHÃ_09H_11H"
    if regime == "MODERADO":
        return "REGIME_MODERADO_RUÍDO"
    if regime == "LATERAL":
        return "REGIME_LATERAL"
    return "OUTRO_RUÍDO_M5"


def calcular_metricas_excursao(simbolo, direcao, preco_in, preco_out, max_high, min_low):
    pip = ponto_pip_ativo(simbolo)
    if direcao == "COMPRAR":
        var_pct = ((preco_out - preco_in) / preco_in) * 100.0
        var_pips = (preco_out - preco_in) / pip
        mfe_pct = ((max_high - preco_in) / preco_in) * 100.0 if max_high is not None else None
        mae_pct = ((min_low - preco_in) / preco_in) * 100.0 if min_low is not None else None
    else:
        var_pct = ((preco_in - preco_out) / preco_in) * 100.0
        var_pips = (preco_in - preco_out) / pip
        mfe_pct = ((preco_in - min_low) / preco_in) * 100.0 if min_low is not None else None
        mae_pct = ((preco_in - max_high) / preco_in) * 100.0 if max_high is not None else None

    return {
        "variacao_pct": _safe_float(var_pct, 5),
        "variacao_pips": _safe_float(var_pips, 2),
        "mfe_pct": _safe_float(mfe_pct, 5),
        "mae_pct": _safe_float(mae_pct, 5),
    }


def verificar_corpo_pavio_gatilho(info_vela, direcao, corpo_min_pct=CORPO_MIN_PCT_GATILHO):
    corpo_pct = info_vela.get("corpo_pct", np.nan)
    dir_vela = info_vela.get("direcao_vela", "DOJI")
    if np.isnan(corpo_pct) or corpo_pct < corpo_min_pct:
        return False
    if direcao == "COMPRAR" and dir_vela != "ALTA":
        return False
    if direcao == "VENDER" and dir_vela != "BAIXA":
        return False
    return True


def verificar_alinhamento_m15(info_vela, direcao):
    dist_m15 = info_vela.get("dist_sma21_m15", np.nan)
    slope_m15 = info_vela.get("slope_sma21_m15", np.nan)
    if np.isnan(dist_m15) or np.isnan(slope_m15):
        return False
    if direcao == "COMPRAR":
        return bool(dist_m15 > 0.0 and slope_m15 > 0.0)
    if direcao == "VENDER":
        return bool(dist_m15 < 0.0 and slope_m15 < 0.0)
    return False


def verificar_alinhamento_h1(info_vela, direcao):
    dist_h1 = info_vela.get("dist_sma21_h1", np.nan)
    slope_h1 = info_vela.get("slope_sma21_h1", np.nan)
    if np.isnan(dist_h1) or np.isnan(slope_h1):
        return False
    if direcao == "COMPRAR":
        return bool(dist_h1 > 0.0 and slope_h1 > 0.0)
    if direcao == "VENDER":
        return bool(dist_h1 < 0.0 and slope_h1 < 0.0)
    return False


def verificar_contra_tendencia_forte_h1(info_vela, direcao):
    dist_h1 = info_vela.get("dist_sma21_h1", np.nan)
    slope_h1 = info_vela.get("slope_sma21_h1", np.nan)
    if np.isnan(dist_h1) or np.isnan(slope_h1):
        return False
    if direcao == "COMPRAR" and dist_h1 <= -0.0005 and slope_h1 < -0.00005:
        return True
    if direcao == "VENDER" and dist_h1 >= 0.0005 and slope_h1 > 0.00005:
        return True
    return False


def montar_registro_plano_bd(
    op,
    dia_teste,
    status_execucao,
    piso_efetivo,
    pnl_usd,
    motivo_erro=None,
    motivo_bloqueio=None,
):
    simbolo_op = op["simbolo"]
    direcao = op["direcao"]
    confianca = op["confianca"]
    prob_bruta = op["prob_bruta"]
    regime_op = op["regime"]
    dt_brt = op["dt_brt"]
    info_op = op["info_vela"]
    preco_in = op["preco_entrada"]
    preco_out = op["preco_saida"]
    acertou = op["acertou"]

    excursao = calcular_metricas_excursao(
        simbolo=simbolo_op,
        direcao=direcao,
        preco_in=preco_in,
        preco_out=preco_out,
        max_high=op["max_high_h"],
        min_low=op["min_low_h"],
    )
    erro_prob_abs = (
        round(abs(float(op["subiu_real"]) - float(prob_bruta)), 6)
        if prob_bruta is not None
        else None
    )

    return {
        "grupo": "PORTFOLIO_UNICO",
        "timeframe": MODO_TIMEFRAME,
        "status_execucao": status_execucao,
        "data_pregao": dia_teste.strftime("%Y-%m-%d"),
        "horario_brt": dt_brt.strftime("%H:%M"),
        "hora_cheia": str(dt_brt.hour),
        "sessao_mercado": classificar_sessao_brt(dt_brt),
        "simbolo": simbolo_op,
        "direcao": direcao,
        "resultado": "WIN" if acertou else "LOSS",
        "confianca": round(float(confianca), 2),
        "prob_bruta": _safe_float(prob_bruta, 6),
        "score_ranking": _safe_float(op.get("score_ranking"), 3),
        "piso_usado": round(float(piso_efetivo), 2),
        "regime": regime_op,
        "regime_alta_vol": bool(op.get("regime_alta_vol", True)),
        "m15_alinhado": bool(op.get("m15_alinhado", False)),
        "h1_alinhado": bool(op.get("h1_alinhado", False)),
        "status_noticia": op.get("status_noticia", "LIVRE"),
        "vies_noticia_par": int(op.get("vies_noticia_par", 0)),
        "motivo_noticia": op.get("motivo_noticia"),
        "corpo_pct": _safe_float(info_op.get("corpo_pct"), 4),
        "atr": _safe_float(info_op.get("atr"), 6),
        "atr_ratio": _safe_float(info_op.get("atr_ratio"), 4),
        "spread_norm": _safe_float(info_op.get("spread_norm"), 5),
        "dist_sma21": _safe_float(info_op.get("dist_sma21"), 6),
        "slope_sma21": _safe_float(info_op.get("slope_sma21"), 6),
        "dist_sma21_m15": _safe_float(info_op.get("dist_sma21_m15"), 6),
        "slope_sma21_m15": _safe_float(info_op.get("slope_sma21_m15"), 6),
        "dist_sma21_h1": _safe_float(info_op.get("dist_sma21_h1"), 6),
        "slope_sma21_h1": _safe_float(info_op.get("slope_sma21_h1"), 6),
        "rsi": _safe_float(info_op.get("rsi"), 2),
        "preco_entrada": float(preco_in),
        "preco_saida": float(preco_out),
        "variacao_pct": excursao["variacao_pct"],
        "variacao_pips": excursao["variacao_pips"],
        "mfe_pct": excursao["mfe_pct"],
        "mae_pct": excursao["mae_pct"],
        "alvo_real_binario": int(op["subiu_real"]),
        "erro_prob_abs": erro_prob_abs,
        "horizonte_velas": int(HORIZONTE_VELAS),
        "motivo_erro": motivo_erro,
        "motivo_bloqueio": motivo_bloqueio,
        "pnl_usd": round(float(pnl_usd), 2),
    }


def selecionar_5_entradas_max_4_falsas(candidatos_validos, rng, qtd_alvo=QTD_ENTRADAS_SORTEADAS_DIA, max_falsas=MAX_FALSAS_ENTRADAS_NAS_5):
    if not candidatos_validos:
        return []

    if len(candidatos_validos) <= qtd_alvo:
        selecionadas = list(candidatos_validos)
    else:
        selecionadas = rng.sample(candidatos_validos, qtd_alvo)

    qtd_falsas = sum(1 for op in selecionadas if not op["acertou"])
    if qtd_falsas > max_falsas:
        ids_selecionados = {id(op) for op in selecionadas}
        wins_disponiveis = [op for op in candidatos_validos if op["acertou"] and id(op) not in ids_selecionados]
        if wins_disponiveis:
            idx_falsa = next((i for i, op in enumerate(selecionadas) if not op["acertou"]), None)
            if idx_falsa is not None:
                selecionadas[idx_falsa] = rng.choice(wins_disponiveis)

    selecionadas.sort(key=lambda x: x["dt_brt"])
    return selecionadas


def resumir_falsas_entradas(registros):
    if not registros:
        return {
            "total": 0,
            "por_ativo": {},
            "por_regime": {},
            "por_hora": {},
            "por_motivo": {},
            "alta_conviccao_68_mais": 0,
            "conviccao_media": 0.0,
        }

    por_ativo = {}
    por_regime = {}
    por_hora = {}
    por_motivo = {}
    confs = []
    alta_68 = 0

    for item in registros:
        ativo = item.get("simbolo", "DESCONHECIDO")
        regime = item.get("regime", "DESCONHECIDO")
        hora = str(item.get("hora_cheia", ""))
        motivo = item.get("motivo_erro", "N/A")
        conf = float(item.get("confianca", 0.0) or 0.0)

        por_ativo[ativo] = por_ativo.get(ativo, 0) + 1
        por_regime[regime] = por_regime.get(regime, 0) + 1
        por_hora[hora] = por_hora.get(hora, 0) + 1
        por_motivo[motivo] = por_motivo.get(motivo, 0) + 1
        confs.append(conf)
        if conf >= 68.0:
            alta_68 += 1

    return {
        "total": len(registros),
        "por_ativo": por_ativo,
        "por_regime": por_regime,
        "por_hora": por_hora,
        "por_motivo": por_motivo,
        "alta_conviccao_68_mais": alta_68,
        "conviccao_media": float(np.mean(confs)) if confs else 0.0,
    }


def salvar_registros_json(registros, caminho_arquivo, sobrescrever=False, chave_unica_fn=None):
    existentes = []
    if not sobrescrever and os.path.exists(caminho_arquivo):
        try:
            with open(caminho_arquivo, "r", encoding="utf-8") as f:
                conteudo = json.load(f)
                if isinstance(conteudo, list):
                    existentes = conteudo
        except (json.JSONDecodeError, OSError):
            existentes = []

    if chave_unica_fn is None:
        chave_unica_fn = lambda r: (
            r.get("grupo"),
            r.get("timeframe"),
            r.get("status_execucao"),
            r.get("data_pregao"),
            r.get("horario_brt"),
            r.get("simbolo"),
            r.get("direcao"),
            r.get("confianca"),
        )

    chaves_existentes = {chave_unica_fn(r) for r in existentes}
    novos = []
    for item in registros:
        chave = chave_unica_fn(item)
        if chave not in chaves_existentes:
            chaves_existentes.add(chave)
            novos.append(item)

    combinado = existentes + novos
    with open(caminho_arquivo, "w", encoding="utf-8") as f:
        json.dump(combinado, f, indent=2, ensure_ascii=False)
    return len(novos), len(combinado)


def salvar_resumo_diario_csv(df_resumo, caminho_arquivo):
    if df_resumo is None or df_resumo.empty:
        return False
    df_resumo.to_csv(caminho_arquivo, index=False)
    return True


def obter_ultimos_dias_uteis(qtd_dias=DIAS_UTEIS_SIMULAR):
    agora = datetime.datetime.now()
    if agora.weekday() >= 5:
        cursor = agora.date() - datetime.timedelta(days=(agora.weekday() - 4))
    elif agora.time() >= datetime.time(16, 0):
        cursor = agora.date()
    else:
        cursor = agora.date() - datetime.timedelta(days=1)

    dias = []
    while len(dias) < qtd_dias:
        if cursor.weekday() < 5:
            dias.append(cursor)
        cursor -= datetime.timedelta(days=1)
    return sorted(dias)


def escolher_modo_simulacao():
    dias_mes = obter_ultimos_dias_uteis(DIAS_UTEIS_SIMULAR)
    ultimo_pregao = dias_mes[-1]
    nomes_ativos = " + ".join(ATIVOS_CARTEIRA.keys())

    print("\n" + "=" * 75)
    print(f" 🎛️ SIMULADOR DE PORTFÓLIO ÚNICO — {nomes_ativos} [{MODO_TIMEFRAME}]")
    print("=" * 75)
    print(f"  [1] Último pregão útil ({ultimo_pregao.strftime('%d/%m/%Y - %a')}) [Mostra treino]")
    print("  [2] Dia aleatório do mês (últimos 22 pregões)     [Mostra treino]")
    print("  [3] Mês completo (últimos 22 pregões)             [Treino oculto]")
    print("=" * 75)
    escolha = input("👉 Escolha [1, 2 ou 3] (Enter = 1): ").strip()

    if escolha == "2":
        dia_sorteado = random.choice(dias_mes)
        print(f"🎲 Pregão sorteado: {dia_sorteado.strftime('%d/%m/%Y (%a)')}")
        return [dia_sorteado], True, 1

    if escolha == "3":
        return dias_mes, False, 0

    return [ultimo_pregao], True, 1


def calcular_mapas_mercado(df_m5_raw, simbolo, df_m15_raw=None, df_h1_raw=None, periodo=14, janela_media=100):
    open_p = df_m5_raw['open']
    high = df_m5_raw['high']
    low = df_m5_raw['low']
    close = df_m5_raw['close']
    prev_close = close.shift(1)

    tr = pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low - prev_close).abs()
    ], axis=1).max(axis=1)

    atr = tr.rolling(window=periodo, min_periods=periodo).mean()
    atr_media = atr.rolling(window=janela_media, min_periods=20).mean()
    atr_ratio = atr / atr_media

    ponto = 0.01 if "JPY" in str(simbolo).upper() else 0.0001
    if 'spread' in df_m5_raw.columns:
        spread_norm = (df_m5_raw['spread'].astype(float) * ponto) / (atr + 1e-10)
    else:
        spread_norm = pd.Series(0.0, index=df_m5_raw.index)

    sma21 = close.rolling(window=21, min_periods=21).mean()
    dist_sma21 = (close - sma21) / (sma21 + 1e-10)
    slope_sma21 = (sma21 - sma21.shift(3)) / (sma21.shift(3) + 1e-10)

    delta = close.diff()
    gain = delta.where(delta > 0, 0.0).rolling(window=14, min_periods=14).mean()
    loss = (-delta.where(delta < 0, 0.0)).rolling(window=14, min_periods=14).mean()
    rs = gain / (loss + 1e-10)
    rsi = 100.0 - (100.0 / (1.0 + rs))

    amplitude = high - low
    corpo = (close - open_p).abs()
    corpo_pct = np.where(amplitude > 0, corpo / amplitude, 0.0)
    direcao_vela = np.where(close > open_p, "ALTA", np.where(close < open_p, "BAIXA", "DOJI"))

    df_m5_aux = pd.DataFrame({"time_fechamento_m5": df_m5_raw["time"] + 300}).sort_values("time_fechamento_m5")

    # Alinhamento macro M15 (apenas velas M15 fechadas até dt_base, zero data leakage)
    dist_m15_arr = np.full(len(df_m5_raw), np.nan)
    slope_m15_arr = np.full(len(df_m5_raw), np.nan)
    if df_m15_raw is not None and not df_m15_raw.empty:
        df_m15 = df_m15_raw.copy().sort_values("time").reset_index(drop=True)
        sma21_m15 = df_m15["close"].rolling(window=21, min_periods=21).mean()
        df_m15["dist_sma21_m15"] = (df_m15["close"] - sma21_m15) / (sma21_m15 + 1e-10)
        df_m15["slope_sma21_m15"] = (sma21_m15 - sma21_m15.shift(2)) / (sma21_m15.shift(2) + 1e-10)
        df_m15["time_fechamento_m15"] = df_m15["time"] + 900

        merged_m15 = pd.merge_asof(
            df_m5_aux,
            df_m15[["time_fechamento_m15", "dist_sma21_m15", "slope_sma21_m15"]].dropna().sort_values("time_fechamento_m15"),
            left_on="time_fechamento_m5",
            right_on="time_fechamento_m15",
            direction="backward",
        )
        dist_m15_arr = merged_m15["dist_sma21_m15"].values
        slope_m15_arr = merged_m15["slope_sma21_m15"].values

    # Alinhamento macro H1 (apenas velas H1 fechadas até dt_base, zero data leakage)
    dist_h1_arr = np.full(len(df_m5_raw), np.nan)
    slope_h1_arr = np.full(len(df_m5_raw), np.nan)
    if df_h1_raw is not None and not df_h1_raw.empty:
        df_h1 = df_h1_raw.copy().sort_values("time").reset_index(drop=True)
        sma21_h1 = df_h1["close"].rolling(window=21, min_periods=21).mean()
        df_h1["dist_sma21_h1"] = (df_h1["close"] - sma21_h1) / (sma21_h1 + 1e-10)
        df_h1["slope_sma21_h1"] = (sma21_h1 - sma21_h1.shift(2)) / (sma21_h1.shift(2) + 1e-10)
        df_h1["time_fechamento_h1"] = df_h1["time"] + 3600

        merged_h1 = pd.merge_asof(
            df_m5_aux,
            df_h1[["time_fechamento_h1", "dist_sma21_h1", "slope_sma21_h1"]].dropna().sort_values("time_fechamento_h1"),
            left_on="time_fechamento_m5",
            right_on="time_fechamento_h1",
            direction="backward",
        )
        dist_h1_arr = merged_h1["dist_sma21_h1"].values
        slope_h1_arr = merged_h1["slope_sma21_h1"].values

    datas = df_m5_raw['dt_abertura']
    return {
        "atr": dict(zip(datas, atr)),
        "atr_ratio": dict(zip(datas, atr_ratio)),
        "spread_norm": dict(zip(datas, spread_norm)),
        "dist_sma21": dict(zip(datas, dist_sma21)),
        "slope_sma21": dict(zip(datas, slope_sma21)),
        "rsi": dict(zip(datas, rsi)),
        "corpo_pct": dict(zip(datas, corpo_pct)),
        "direcao_vela": dict(zip(datas, direcao_vela)),
        "dist_sma21_m15": dict(zip(datas, dist_m15_arr)),
        "slope_sma21_m15": dict(zip(datas, slope_m15_arr)),
        "dist_sma21_h1": dict(zip(datas, dist_h1_arr)),
        "slope_sma21_h1": dict(zip(datas, slope_h1_arr)),
    }


def avaliar_regime_mercado(info_vela, limiar_compra_ativo=LIMIAR_COMPRA_BASE):
    piso_base_pct = limiar_compra_ativo * 100.0
    dist = info_vela.get("dist_sma21", 0.0)
    slope = info_vela.get("slope_sma21", 0.0)
    rsi = info_vela.get("rsi", 50.0)

    if np.isnan(dist) or np.isnan(slope) or np.isnan(rsi):
        return "MODERADO", 5, max(51.0, piso_base_pct + BONUS_PISO_REGIME_MODERADO_PCT)

    tendencia_alta = (dist >= 0.00025) and (slope > 0.00003) and (45.0 <= rsi <= 75.0)
    tendencia_baixa = (dist <= -0.00025) and (slope < -0.00003) and (25.0 <= rsi <= 55.0)

    if tendencia_alta or tendencia_baixa:
        return "DIRECAO", 7, max(51.0, piso_base_pct)

    if abs(dist) < 0.00018 and abs(slope) < 0.00002:
        return "LATERAL", 3, max(51.0, piso_base_pct + BONUS_PISO_REGIME_LATERAL_PCT)

    return "MODERADO", 5, max(51.0, piso_base_pct + BONUS_PISO_REGIME_MODERADO_PCT)


def preparar_sessao_portfolio(roteador, dia_teste):
    if not mt5.initialize():
        return {}

    fim_busca_mt5 = datetime.datetime.combine(dia_teste, HORA_FIM_OPS_BRT) + OFFSET_SERVIDOR_MT5 + datetime.timedelta(hours=1)
    dados_sessao = {}

    for simbolo, coletor in roteador.coletores.items():
        rates_m5 = mt5.copy_rates_from(simbolo, mt5.TIMEFRAME_M5, fim_busca_mt5, 450)
        rates_m1 = mt5.copy_rates_from(simbolo, mt5.TIMEFRAME_M1, fim_busca_mt5, 2000)
        rates_m10 = mt5.copy_rates_from(simbolo, mt5.TIMEFRAME_M10, fim_busca_mt5, 250)
        rates_m15 = mt5.copy_rates_from(simbolo, mt5.TIMEFRAME_M15, fim_busca_mt5, 200)
        rates_h1 = mt5.copy_rates_from(simbolo, mt5.TIMEFRAME_H1, fim_busca_mt5, 120)

        if rates_m5 is None or rates_m1 is None or rates_m10 is None:
            continue

        rates_externos = {}
        usar_macro = roteador.carteira[simbolo]["usar_macro"]
        if usar_macro and coletor.ativos_macro_ativos:
            ok_ext = True
            for ativo_ext in coletor.ativos_macro_ativos:
                mt5.symbol_select(ativo_ext, True)
                r_ext = mt5.copy_rates_from(ativo_ext, mt5.TIMEFRAME_M5, fim_busca_mt5, 480)
                if r_ext is None:
                    ok_ext = False
                    break
                rates_externos[ativo_ext] = r_ext
            if not ok_ext:
                continue

        df_m5_raw = pd.DataFrame(rates_m5)
        df_m5_raw['dt_abertura'] = pd.to_datetime(df_m5_raw['time'], unit='s')
        df_m15_raw = pd.DataFrame(rates_m15) if rates_m15 is not None else None
        df_h1_raw = pd.DataFrame(rates_h1) if rates_h1 is not None else None
        mapas_mkt = calcular_mapas_mercado(df_m5_raw, simbolo=simbolo, df_m15_raw=df_m15_raw, df_h1_raw=df_h1_raw)

        df_fundido = coletor._alinhar_timeframes(
            coletor._adicionar_indicadores(df_m5_raw),
            coletor._adicionar_indicadores(pd.DataFrame(rates_m1)),
            coletor._adicionar_indicadores(pd.DataFrame(rates_m10)),
            treinar_scalers=False,
            cols_usar=coletor.features_estacionarias
        )

        if usar_macro and coletor.ativos_macro_ativos:
            ok_merge = True
            for ativo_ext in coletor.ativos_macro_ativos:
                df_macro = coletor._preparar_bloco_macro(pd.DataFrame(rates_externos[ativo_ext]), ativo_ext, treinar_scaler=False)
                if df_macro is None or df_macro.empty:
                    ok_merge = False
                    break
                df_fundido = pd.merge_asof(df_fundido, df_macro, on='time', direction='backward')
            if not ok_merge:
                continue

        df_fundido = df_fundido.dropna().reset_index(drop=True)
        df_fundido['dt_sinal_mt5'] = pd.to_datetime(df_fundido['time'], unit='s')
        cols_feat = [c for c in df_fundido.columns if c not in ['time', 'dt_sinal_mt5']]

        mapa_velas = {}
        dict_close = dict(zip(df_m5_raw['dt_abertura'], df_m5_raw['close']))
        dict_high = dict(zip(df_m5_raw['dt_abertura'], df_m5_raw['high']))
        dict_low = dict(zip(df_m5_raw['dt_abertura'], df_m5_raw['low']))

        for i in range(coletor.tamanho_janela, len(df_fundido)):
            dt_disp = df_fundido.loc[i, 'dt_sinal_mt5']
            dt_base = dt_disp - datetime.timedelta(minutes=5)
            if dt_base not in dict_close:
                continue
            janela = df_fundido[cols_feat].values[i - coletor.tamanho_janela + 1 : i + 1]
            mapa_velas[dt_disp] = {
                "janela": janela,
                "atr": mapas_mkt["atr"].get(dt_base, np.nan),
                "atr_ratio": mapas_mkt["atr_ratio"].get(dt_base, np.nan),
                "spread_norm": mapas_mkt["spread_norm"].get(dt_base, np.nan),
                "dist_sma21": mapas_mkt["dist_sma21"].get(dt_base, np.nan),
                "slope_sma21": mapas_mkt["slope_sma21"].get(dt_base, np.nan),
                "rsi": mapas_mkt["rsi"].get(dt_base, np.nan),
                "corpo_pct": mapas_mkt["corpo_pct"].get(dt_base, np.nan),
                "direcao_vela": mapas_mkt["direcao_vela"].get(dt_base, "DOJI"),
                "dist_sma21_m15": mapas_mkt["dist_sma21_m15"].get(dt_base, np.nan),
                "slope_sma21_m15": mapas_mkt["slope_sma21_m15"].get(dt_base, np.nan),
                "dist_sma21_h1": mapas_mkt["dist_sma21_h1"].get(dt_base, np.nan),
                "slope_sma21_h1": mapas_mkt["slope_sma21_h1"].get(dt_base, np.nan),
                "preco_entrada": dict_close[dt_base],
            }

        dados_sessao[simbolo] = {
            "mapa_velas": mapa_velas,
            "dict_close": dict_close,
            "dict_high": dict_high,
            "dict_low": dict_low,
        }

    mt5.shutdown()
    return dados_sessao


if __name__ == "__main__":
    dias_uteis, modo_dia_unico, verbose_treino = escolher_modo_simulacao()
    t_inicio_execucao = time.perf_counter()
    inicio_relogio = datetime.datetime.now()

    if LIMPAR_TELEMETRIA_ANTES_SIMULAR:
        limpar_arquivos_telemetria_backtest()

    roteador = RoteadorPortfolio(
        carteira=ATIVOS_CARTEIRA,
        nome_grupo="PORTFOLIO_UNICO",
        limiar_compra=LIMIAR_COMPRA_BASE,
        limiar_venda=LIMIAR_VENDA_BASE,
        confianca_max_teto=CONFIANCA_MAX_TETO,
        horas_bloqueadas=HORAS_BLOQUEADAS_BRT,
        max_ops_dia=MAX_ENTRADAS_DIA_TETO,
        max_losses_dia=MAX_LOSSES_ABSOLUTOS_DIA,
        max_losses_seguidos_ativo=MAX_LOSSES_SEGUIDOS_ATIVO,
        penalidade_loss_ativo=PENALIDADE_LOSS_ATIVO,
        escalonamento_loss_dia=ESCALONAMENTO_LOSS_DIA,
        ativar_memoria_erros=False,
        ativar_noticias=ATIVAR_NOTICIAS,
        noticias_antes=NOTICIAS_ANTES_MIN,
        noticias_depois=NOTICIAS_DEPOIS_MIN,
        janela_pos_vies_min=JANELA_POS_VIES_MIN,
        bloquear_feriados=BLOQUEAR_FERIADOS_NOTICIAS,
        incluir_feriados_oficiais=INCLUIR_FERIADOS_OFICIAIS,
        caminho_csv_noticias=CAMINHO_HISTORICO_NOTICIAS,
        atr_ratio_min=ATR_RATIO_MIN_ALTA_VOL,
        ativar_filtro_falsas_entradas=ATIVAR_FILTRO_FALSAS_ENTRADAS,
        min_falsas_para_cautela=MIN_FALSAS_PARA_CAUTELA,
        bonus_conv_falsa_entrada=BONUS_CONV_FALSAS_ENTRADAS,
        ativar_filtro_9h=ATIVAR_FILTRO_9H,
        bonus_conv_9h=BONUS_CONV_9H,
        horizonte_velas=HORIZONTE_VELAS,
        modo_live=False,
    )

    cobertura_noticias_resumo = []
    todos_filtros_fn = list(roteador.filtros_noticias.items())
    if getattr(roteador, "filtro_noticias_global", None) is not None:
        todos_filtros_fn.append(("GLOBAL_CARTEIRA", roteador.filtro_noticias_global))

    for idx_fn, (sim_fn, fn) in enumerate(todos_filtros_fn):
        fn.bloquear_feriados = BLOQUEAR_FERIADOS_NOTICIAS
        fn.incluir_feriados_oficiais = INCLUIR_FERIADOS_OFICIAIS
        fn.impactos_bloqueados = {imp.strip().lower() for imp in IMPACTOS_BLOQUEADOS_NOTICIAS}
        fn.caminho_fallback_local = CAMINHO_HISTORICO_NOTICIAS
        forcar_este = FORCAR_ATUALIZACAO_NOTICIAS and (idx_fn == 0)
        if hasattr(fn, "carregar_base_completa"):
            fn.carregar_base_completa(
                data_inicio=dias_uteis[0],
                data_fim=dias_uteis[-1],
                forcar_atualizacao=forcar_este,
            )
        else:
            fn.carregar_feed_ao_vivo(forcar_atualizacao=forcar_este)
        if hasattr(fn, "relatorio_cobertura"):
            cob = fn.relatorio_cobertura(dias_uteis[0], dias_uteis[-1])
            cobertura_noticias_resumo.append((sim_fn, cob))

    ativos_lista = list(ATIVOS_CARTEIRA.keys())
    pisos_str = " | ".join(
        f"{s}:{cfg.get('limiar_compra', LIMIAR_COMPRA_BASE)*100:.1f}%"
        for s, cfg in ATIVOS_CARTEIRA.items()
    )
    dists_ativos = [cfg.get("dist_sma21_max", DIST_SMA21_MAX_ABS) for cfg in ATIVOS_CARTEIRA.values()]

    print("\n" + "=" * 100)
    print(f" 🌐 BACKTEST PORTFÓLIO ÚNICO — {' + '.join(ativos_lista)} [{MODO_TIMEFRAME} + M15 | BANCA ÚNICA]")
    print(f" 🗓️ Período Alvo  : {dias_uteis[0].strftime('%d/%m/%Y')} até {dias_uteis[-1].strftime('%d/%m/%Y')} ({len(dias_uteis)} pregão(ões))")
    print(f" 💰 Gestão Única  : Banca ${BANCA_INICIAL:.2f} | Mão Fixa ${VALOR_ENTRADA_FIXO_USD:.2f} | Loss Máx/Dia ${LOSS_MAXIMO_DIA_USD:.2f}")
    print(f" 🎯 Pisos Ativos  : {pisos_str} | Moderado +{BONUS_PISO_REGIME_MODERADO_PCT:.1f}% (M15 Obrigatório: {'SIM' if EXIGIR_ALINHAMENTO_M15_NO_MODERADO else 'NÃO'}) | Teto: {CONFIANCA_MAX_TETO:.1f}%")
    print(f" 🧪 Fase 1 Labs   : Corpo/Pavio: {'ATIVO (>=' + str(int(CORPO_MIN_PCT_GATILHO*100)) + '%)' if FILTRAR_CORPO_PAVIO_GATILHO else 'OFF (Só Telemetria)'} | NearMiss: {'ATIVO (>=' + str(CONFIANCA_MIN_NEAR_MISS) + '%)' if GRAVAR_SOMBRA_NEAR_MISS else 'OFF'}")
    print(f" ⚡ Filtro AltaVol: {'ATIVO' if FILTRAR_ALTA_VOLATILIDADE_ENTRADA else 'DESATIVADO'} | Horas BRT: {HORAS_ALTA_LIQUIDEZ_BRT} | Regras por Ativo: ATIVAS")
    print(f" 🛡️ Anti-Exaustão : {'ATIVO' if FILTRAR_EXAUSTAO_ENTRADA else 'DESATIVADO'} | RSI: {RSI_MIN_ENTRADA:.0f}..{RSI_MAX_ENTRADA:.0f} | DistSMA21: Por Ativo ({min(dists_ativos):.4f}..{max(dists_ativos):.4f})")
    if cobertura_noticias_resumo:
        _, cob0 = cobertura_noticias_resumo[-1]
        print(
            f" 📰 Base Notícias : {cob0['total_base']} eventos totais | "
            f"{cob0['no_periodo']} no período ({cob0['noticias_periodo']} notícias, {cob0.get('com_vies_periodo', 0)} com viés actual/forecast, {cob0['feriados_periodo']} feriados)"
        )
    print(f" 🧹 JSON Backtest : {'LIMPEZA AUTOMÁTICA ATIVA' if LIMPAR_TELEMETRIA_ANTES_SIMULAR else 'ACUMULATIVO'} -> '{os.path.basename(CAMINHO_JSON_TELEMETRIA_CNN)}'")
    print(f" ⏱️ Início        : {inicio_relogio.strftime('%H:%M:%S')}")
    print("=" * 100 + "\n")

    banca_atual = BANCA_INICIAL
    pico_banca = BANCA_INICIAL
    max_dd_pct = 0.0

    resumo_dias = []
    tempos_dias = []
    tempo_treino_total = 0.0
    tempo_simulacao_total = 0.0
    placar_por_ativo = {s: {"w": 0, "l": 0} for s in ativos_lista}
    total_w, total_l = 0, 0
    total_bloq_not, total_bloq_vies_not, total_bloq_atr, total_bloq_alta_vol, total_bloq_exaustao, total_bloq_regime_piso, total_bloq_corpo, total_bloq_macro_m15 = 0, 0, 0, 0, 0, 0, 0, 0
    total_sombras_near_miss = 0
    falsas_entradas_todas = []
    entradas_win_todas = []
    telemetria_cnn_todas = []
    heartbeats_todos = []

    for dia_teste in dias_uteis:
        t_dia = time.perf_counter()
        rng_dia = random.Random(int(dia_teste.strftime("%Y%m%d")) + int(LIMIAR_COMPRA_BASE * 1000))

        if modo_dia_unico:
            print(f"\n📅 --- PREPARANDO PREGÃO {dia_teste.strftime('%d/%m/%Y')} ({dia_teste.strftime('%a')}) ---")

        corte_treino_mt5 = datetime.datetime.combine(dia_teste, HORA_CORTE_TREINO_BRT) + OFFSET_SERVIDOR_MT5
        inicio_sessao_mt5 = datetime.datetime.combine(dia_teste, HORA_INICIO_OPS_BRT) + OFFSET_SERVIDOR_MT5
        fim_sessao_mt5 = datetime.datetime.combine(dia_teste, HORA_FIM_OPS_BRT) + OFFSET_SERVIDOR_MT5

        t_treino = time.perf_counter()
        ok_treino = roteador.treinar_carteira(
            data_corte_mt5=corte_treino_mt5,
            num_velas_m5=NUM_VELAS_TREINO,
            min_velas=MIN_VELAS_TREINO,
            seed=42,
            verbose_treino=verbose_treino,
            # FASE 2b: nao salvar modelo a cada dia da simulacao (22 dias x
            # 4 ativos gerariam ~88 conjuntos de arquivos em modelos/).
            salvar_modelo=False,
        )
        tempo_treino_total += time.perf_counter() - t_treino

        t_sim = time.perf_counter()
        dados_sessao = preparar_sessao_portfolio(roteador, dia_teste) if ok_treino else {}
        roteador.resetar_dia()

        if not dados_sessao:
            tempo_simulacao_total += time.perf_counter() - t_sim
            print(f"⏭️ Pulando {dia_teste.strftime('%d/%m/%Y')} — dados insuficientes.")
            continue

        banca_inicio_dia = banca_atual
        loss_dia_usd = 0.0
        entradas_log_dia = []
        w_dia_total, l_dia_total = 0, 0

        velas_avaliadas_dia = 0
        ultima_vela_brt_str = None
        maior_conf_dia = 0.0
        ativo_maior_conf_dia = None
        direcao_maior_conf_dia = None
        motivo_maior_conf_dia = "SEM_SINAL_RELEVANTE"

        candidatos_dia = []
        sombras_near_miss_dia = []
        cursor_mt5 = inicio_sessao_mt5
        while cursor_mt5 <= fim_sessao_mt5:
            dt_expiracao_mt5 = cursor_mt5 + datetime.timedelta(minutes=MINUTOS_EXPIRACAO)
            dt_abertura_futura_mt5 = dt_expiracao_mt5 - datetime.timedelta(minutes=5)
            dt_brt = cursor_mt5 - OFFSET_SERVIDOR_MT5
            velas_avaliadas_dia += 1
            ultima_vela_brt_str = dt_brt.strftime("%H:%M")

            candidatos = []
            mapa_reg = {}
            for simbolo, pacote in dados_sessao.items():
                info_vela = pacote["mapa_velas"].get(cursor_mt5)
                if info_vela is None or dt_abertura_futura_mt5 not in pacote["dict_close"]:
                    continue

                cfg_ativo = ATIVOS_CARTEIRA[simbolo]
                horas_bloq_ativo = cfg_ativo.get("horas_bloqueadas", HORAS_BLOQUEADAS_BRT)
                atr_min_ativo = cfg_ativo.get("atr_ratio_min", ATR_RATIO_MIN_ALTA_VOL)
                dist_max_ativo = cfg_ativo.get("dist_sma21_max", DIST_SMA21_MAX_ABS)

                if dt_brt.hour in horas_bloq_ativo:
                    continue

                atr_r = info_vela.get("atr_ratio", np.nan)
                em_hora_liq = dt_brt.hour in HORAS_ALTA_LIQUIDEZ_BRT
                em_atr_alta_vol = (not np.isnan(atr_r)) and (atr_r >= atr_min_ativo)
                regime_alta_vol = bool(em_hora_liq and em_atr_alta_vol)

                if FILTRAR_ALTA_VOLATILIDADE_ENTRADA and not regime_alta_vol:
                    total_bloq_alta_vol += 1
                    continue

                if FILTRAR_EXAUSTAO_ENTRADA:
                    rsi_val = info_vela.get("rsi", np.nan)
                    dist_val = info_vela.get("dist_sma21", np.nan)

                    if np.isnan(rsi_val) or not (RSI_MIN_ENTRADA <= rsi_val <= RSI_MAX_ENTRADA):
                        total_bloq_exaustao += 1
                        continue

                    if np.isnan(dist_val) or abs(dist_val) > dist_max_ativo:
                        total_bloq_exaustao += 1
                        continue

                lim_ativo = float(cfg_ativo.get("limiar_compra", LIMIAR_COMPRA_BASE))
                regime, cota_mkt, conv_min_mkt = avaliar_regime_mercado(info_vela, lim_ativo)
                mapa_reg[simbolo] = (regime, cota_mkt, conv_min_mkt, info_vela, regime_alta_vol, lim_ativo)
                candidatos.append({
                    "simbolo": simbolo,
                    "janela": info_vela["janela"],
                    "atr_ratio": atr_r,
                    "preco_entrada": info_vela["preco_entrada"],
                    "preco_saida": pacote["dict_close"][dt_abertura_futura_mt5],
                })

            escolhido = roteador.selecionar_melhor_entrada(candidatos, dt_brt)
            if escolhido is not None:
                simbolo_op = escolhido["simbolo"]
                direcao = escolhido["direcao"]
                confianca = escolhido["confianca"]
                preco_in = escolhido["preco_entrada"]
                preco_out = escolhido["preco_saida"]
                regime_op, _, conv_min_op, info_op, regime_alta_vol_op, _ = mapa_reg[simbolo_op]

                if confianca > maior_conf_dia:
                    maior_conf_dia = float(confianca)
                    ativo_maior_conf_dia = simbolo_op
                    direcao_maior_conf_dia = direcao
                    motivo_maior_conf_dia = "AVALIADO"

                if FILTRAR_CORPO_PAVIO_GATILHO and not verificar_corpo_pavio_gatilho(info_op, direcao):
                    total_bloq_corpo += 1
                    if confianca == maior_conf_dia:
                        motivo_maior_conf_dia = f"BLOQ_CORPO_PAVIO({info_op.get('corpo_pct', 0)*100:.0f}%)"
                    cursor_mt5 += datetime.timedelta(minutes=5)
                    continue

                m15_alinhado = verificar_alinhamento_m15(info_op, direcao)
                h1_alinhado = verificar_alinhamento_h1(info_op, direcao)
                contra_forte_h1 = verificar_contra_tendencia_forte_h1(info_op, direcao)

                reducao_piso_not = float(escolhido.get("reducao_piso_noticia", 0.0))
                piso_efetivo = max(
                    51.0,
                    conv_min_op
                    + roteador.acrescimo_conviccao_9h(dt_brt)
                    + roteador.acrescimo_conviccao_falsas_entradas(dt_brt)
                    - reducao_piso_not,
                )

                dist_op = info_op.get("dist_sma21", 0.0)
                filtro_direcao_ok = not (
                    regime_op == "DIRECAO"
                    and ((direcao == "COMPRAR" and dist_op < -0.00025) or (direcao == "VENDER" and dist_op > 0.00025))
                )
                exigir_m15 = (
                    (EXIGIR_ALINHAMENTO_M15_NO_MODERADO and regime_op == "MODERADO")
                    or bool(escolhido.get("exigir_alinhamento_m15", False))
                )
                filtro_m15_ok = not (exigir_m15 and not m15_alinhado)
                filtro_h1_direcao_ok = not (BLOQUEAR_CONTRA_TENDENCIA_FORTE_H1 and contra_forte_h1)

                teto_conf = CONFIANCA_MAX_TETO if FILTRAR_EXAUSTAO_ENTRADA else 100.0
                if FILTRAR_EXAUSTAO_ENTRADA and confianca > teto_conf:
                    total_bloq_exaustao += 1
                    if confianca == maior_conf_dia:
                        motivo_maior_conf_dia = f"BLOQ_TETO({confianca:.1f}%>{teto_conf:.1f}%)"
                    cursor_mt5 += datetime.timedelta(minutes=5)
                    continue

                if preco_out != preco_in:
                    pacote_op = dados_sessao[simbolo_op]
                    tempos_horizonte = [
                        cursor_mt5 + datetime.timedelta(minutes=5 * k)
                        for k in range(HORIZONTE_VELAS)
                    ]
                    highs_h = [pacote_op["dict_high"][t] for t in tempos_horizonte if t in pacote_op["dict_high"]]
                    lows_h = [pacote_op["dict_low"][t] for t in tempos_horizonte if t in pacote_op["dict_low"]]
                    max_high_h = max(highs_h) if highs_h else None
                    min_low_h = min(lows_h) if lows_h else None

                    subiu = preco_out > preco_in
                    acertou = (subiu and direcao == "COMPRAR") or (not subiu and direcao == "VENDER")

                    pacote_sinal = {
                        "grupo": "PORTFOLIO_UNICO",
                        "simbolo": simbolo_op,
                        "direcao": direcao,
                        "confianca": confianca,
                        "prob_bruta": escolhido.get("prob_bruta"),
                        "score_ranking": escolhido.get("score_ranking"),
                        "regime": regime_op,
                        "regime_alta_vol": regime_alta_vol_op,
                        "m15_alinhado": m15_alinhado,
                        "h1_alinhado": h1_alinhado,
                        "status_noticia": escolhido.get("status_noticia", "LIVRE"),
                        "vies_noticia_par": int(escolhido.get("vies_noticia_par", 0)),
                        "motivo_noticia": escolhido.get("motivo_noticia"),
                        "piso_usado": piso_efetivo,
                        "info_vela": info_op,
                        "dt_brt": dt_brt,
                        "dt_exp_brt": dt_expiracao_mt5 - OFFSET_SERVIDOR_MT5,
                        "preco_entrada": preco_in,
                        "preco_saida": preco_out,
                        "max_high_h": max_high_h,
                        "min_low_h": min_low_h,
                        "subiu_real": 1 if subiu else 0,
                        "acertou": acertou,
                    }

                    if confianca >= piso_efetivo and filtro_direcao_ok and filtro_m15_ok and filtro_h1_direcao_ok:
                        if confianca == maior_conf_dia:
                            motivo_maior_conf_dia = "CANDIDATO_OFICIAL"
                        candidatos_dia.append(pacote_sinal)
                    else:
                        if not filtro_m15_ok:
                            total_bloq_macro_m15 += 1
                            motivo_bloq = "MODERADO_OU_CHOQUE_SEM_M15"
                        elif not filtro_h1_direcao_ok:
                            total_bloq_macro_m15 += 1
                            motivo_bloq = "CONTRA_TENDENCIA_FORTE_H1"
                        elif confianca < piso_efetivo:
                            total_bloq_regime_piso += 1
                            motivo_bloq = f"ABAIXO_PISO({confianca:.1f}%<{piso_efetivo:.1f}%)"
                        else:
                            total_bloq_regime_piso += 1
                            motivo_bloq = "CONTRA_DIST_SMA21_DIRECAO"

                        if confianca == maior_conf_dia:
                            motivo_maior_conf_dia = motivo_bloq
                        if GRAVAR_SOMBRA_NEAR_MISS and confianca >= CONFIANCA_MIN_NEAR_MISS:
                            sombras_near_miss_dia.append((pacote_sinal, motivo_bloq))

            cursor_mt5 += datetime.timedelta(minutes=5)

        for op_sombra, motivo_bloq in sombras_near_miss_dia:
            pnl_sombra = (VALOR_ENTRADA_FIXO_USD * PAYOUT) if op_sombra["acertou"] else -VALOR_ENTRADA_FIXO_USD
            reg_sombra = montar_registro_plano_bd(
                op=op_sombra,
                dia_teste=dia_teste,
                status_execucao="SOMBRA_NEAR_MISS",
                piso_efetivo=op_sombra["piso_usado"],
                pnl_usd=pnl_sombra,
                motivo_bloqueio=motivo_bloq,
            )
            telemetria_cnn_todas.append(reg_sombra)
            total_sombras_near_miss += 1

        ops_escolhidas_dia = selecionar_5_entradas_max_4_falsas(candidatos_dia, rng_dia)
        prox_liberada_geral = None
        cooldown_por_ativo = {s: None for s in ativos_lista}

        for op in ops_escolhidas_dia:
            simbolo_op = op["simbolo"]
            dt_brt = op["dt_brt"]
            dt_exp_brt = op["dt_exp_brt"]
            piso_usado = op["piso_usado"] + (roteador.losses_dia * ESCALONAMENTO_LOSS_DIA)

            motivo_bloq_op = None
            if loss_dia_usd >= LOSS_MAXIMO_DIA_USD or roteador.atingiu_limite_diario():
                motivo_bloq_op = "LIMITE_DIARIO_LOSS_OU_OPS"
            elif prox_liberada_geral is not None and dt_brt < prox_liberada_geral:
                motivo_bloq_op = "TRADE_ATIVO_OCUPADO"
            elif simbolo_op in roteador.ativos_quarentena_dia:
                motivo_bloq_op = "ATIVO_EM_QUARENTENA"
            elif cooldown_por_ativo.get(simbolo_op) is not None and dt_brt < cooldown_por_ativo[simbolo_op]:
                motivo_bloq_op = "COOLDOWN_POS_LOSS"
            elif op["confianca"] < piso_usado:
                total_bloq_regime_piso += 1
                motivo_bloq_op = f"ESCALONAMENTO_LOSS({op['confianca']:.1f}%<{piso_usado:.1f}%)"

            if motivo_bloq_op is not None:
                if GRAVAR_SOMBRA_NEAR_MISS and op["confianca"] >= CONFIANCA_MIN_NEAR_MISS:
                    pnl_sombra_op = (VALOR_ENTRADA_FIXO_USD * PAYOUT) if op["acertou"] else -VALOR_ENTRADA_FIXO_USD
                    status_sombra = "SOMBRA_OCUPADO" if motivo_bloq_op == "TRADE_ATIVO_OCUPADO" else "SOMBRA_NEAR_MISS"
                    reg_sombra_op = montar_registro_plano_bd(
                        op=op,
                        dia_teste=dia_teste,
                        status_execucao=status_sombra,
                        piso_efetivo=piso_usado,
                        pnl_usd=pnl_sombra_op,
                        motivo_bloqueio=motivo_bloq_op,
                    )
                    telemetria_cnn_todas.append(reg_sombra_op)
                    total_sombras_near_miss += 1
                continue

            direcao = op["direcao"]
            confianca = op["confianca"]
            prob_bruta = op["prob_bruta"]
            regime_op = op["regime"]
            info_op = op["info_vela"]
            preco_in = op["preco_entrada"]
            preco_out = op["preco_saida"]
            acertou = op["acertou"]

            restante_loss_usd = max(0.0, LOSS_MAXIMO_DIA_USD - loss_dia_usd)
            valor_trade = min(VALOR_ENTRADA_FIXO_USD, restante_loss_usd if restante_loss_usd > 0 else VALOR_ENTRADA_FIXO_USD)
            prox_liberada_geral = dt_exp_brt

            if acertou:
                roteador.registrar_resultado(simbolo_op, True)
                lucro_usd = valor_trade * PAYOUT
                banca_atual += lucro_usd
                loss_dia_usd = max(0.0, loss_dia_usd - lucro_usd)
                total_w += 1
                w_dia_total += 1
                placar_por_ativo[simbolo_op]["w"] += 1
                reg_win = montar_registro_plano_bd(
                    op=op,
                    dia_teste=dia_teste,
                    status_execucao="EXECUTADO",
                    piso_efetivo=piso_usado,
                    pnl_usd=lucro_usd,
                )
                entradas_win_todas.append(reg_win)
                telemetria_cnn_todas.append(reg_win)
                tag_q = "✅"
                extra_mot = ""
                var_pips_log = reg_win["variacao_pips"]
            else:
                meta_loss = {
                    "direcao": direcao,
                    "confianca": confianca,
                    "prob_bruta": prob_bruta,
                    "regime": regime_op,
                    "dt_brt": dt_brt,
                    "preco_entrada": preco_in,
                    "preco_saida": preco_out,
                }
                quarentena = roteador.registrar_resultado(simbolo_op, False, meta_falsa_entrada=meta_loss)
                cooldown_por_ativo[simbolo_op] = dt_exp_brt + datetime.timedelta(minutes=COOLDOWN_POS_LOSS_MIN)
                banca_atual -= valor_trade
                loss_dia_usd += valor_trade
                total_l += 1
                l_dia_total += 1
                placar_por_ativo[simbolo_op]["l"] += 1
                lim_ativo_err = float(ATIVOS_CARTEIRA[simbolo_op].get("limiar_compra", LIMIAR_COMPRA_BASE))
                motivo_erro = classificar_motivo_erro(
                    direcao, confianca, regime_op, dt_brt, info_op, lim_ativo_err
                )
                reg_loss = montar_registro_plano_bd(
                    op=op,
                    dia_teste=dia_teste,
                    status_execucao="EXECUTADO",
                    piso_efetivo=piso_usado,
                    pnl_usd=-valor_trade,
                    motivo_erro=motivo_erro,
                )
                falsas_entradas_todas.append(reg_loss)
                telemetria_cnn_todas.append(reg_loss)
                tag_q = "❌ [QUARENTENA]" if quarentena else "❌"
                extra_mot = f" | Motivo: {motivo_erro}"
                var_pips_log = reg_loss["variacao_pips"]

            entradas_log_dia.append(f"{simbolo_op}[{regime_op[:3]}]:{confianca:.0f}%{tag_q[:1]}")

            if modo_dia_unico:
                tag_mtf = f" | M15:{'✅' if op.get('m15_alinhado') else '❌'} H1:{'✅' if op.get('h1_alinhado') else '❌'}"
                tag_not = f" | Not:{op.get('status_noticia')}" if op.get("status_noticia") != "LIVRE" else ""
                print(
                    f"   ⏱️ {dt_brt.strftime('%H:%M')} -> {dt_exp_brt.strftime('%H:%M')} | "
                    f"{simbolo_op:<6} [{regime_op:<7}] | {direcao:<7} ({confianca:.1f}%/{piso_usado:.1f}%) | "
                    f"In: {preco_in:.5f} -> Out: {preco_out:.5f} ({var_pips_log:+.1f} pips) | {tag_q} | Banca: ${banca_atual:.2f}{tag_mtf}{tag_not}{extra_mot}"
                )

            if banca_atual > pico_banca:
                pico_banca = banca_atual
            dd_atual = ((pico_banca - banca_atual) / pico_banca) * 100
            if dd_atual > max_dd_pct:
                max_dd_pct = dd_atual

        tempo_simulacao_total += time.perf_counter() - t_sim
        total_bloq_not += roteador.bloq_noticias_dia
        total_bloq_vies_not += getattr(roteador, "bloq_vies_noticias_dia", 0)
        total_bloq_atr += roteador.bloq_atr_dia

        duracao_dia = time.perf_counter() - t_dia
        tempos_dias.append(duracao_dia)

        ops_dia = w_dia_total + l_dia_total
        wr_dia = (w_dia_total / ops_dia * 100) if ops_dia > 0 else 0.0
        var_dia_usd = banca_atual - banca_inicio_dia
        var_dia_pct = (var_dia_usd / banca_inicio_dia) * 100 if banca_inicio_dia > 0 else 0.0

        heartbeats_todos.append({
            "grupo": "PORTFOLIO_UNICO",
            "timeframe": MODO_TIMEFRAME,
            "data_pregao": dia_teste.strftime("%Y-%m-%d"),
            "status_sessao": "COM_OPERACAO" if ops_dia > 0 else "SEM_ENTRADA",
            "ultima_vela_brt": ultima_vela_brt_str,
            "velas_avaliadas_dia": int(velas_avaliadas_dia),
            "ops_executadas_dia": int(ops_dia),
            "wins_dia": int(w_dia_total),
            "losses_dia": int(l_dia_total),
            "sombras_near_miss_dia": int(len(sombras_near_miss_dia)),
            "maior_confianca_dia": round(float(maior_conf_dia), 2),
            "ativo_maior_confianca": ativo_maior_conf_dia,
            "direcao_maior_confianca": direcao_maior_conf_dia,
            "motivo_top_sinal": motivo_maior_conf_dia,
            "banca_fechamento": round(float(banca_atual), 2),
        })

        resumo_dias.append({
            "data": dia_teste.strftime("%d/%m/%Y"),
            "w": w_dia_total,
            "l": l_dia_total,
            "wr": wr_dia,
            "var_usd": var_dia_usd,
            "var_pct": var_dia_pct,
            "banca_total": banca_atual,
            "tempo_s": round(duracao_dia, 2),
        })

        icone = "🟢" if var_dia_usd > 0 else ("🔴" if var_dia_usd < 0 else "⚪")
        txt_ops = ", ".join(entradas_log_dia) if entradas_log_dia else f"sem sinais (top: {ativo_maior_conf_dia or '-'} {maior_conf_dia:.1f}%)"
        print(
            f"{icone} {dia_teste.strftime('%d/%m/%Y')} ({dia_teste.strftime('%a')}) | "
            f"{w_dia_total:02d}W/{l_dia_total:02d}L ({wr_dia:5.1f}%) | "
            f"Dia: {var_dia_usd:+6.2f}$ ({var_dia_pct:+6.2f}%) | Banca: ${banca_atual:7.2f} | "
            f"Ops: [{txt_ops}]"
        )

    if not resumo_dias:
        print("\n❌ Nenhum pregão simulado.")
        exit()

    fim_relogio = datetime.datetime.now()
    tempo_total = time.perf_counter() - t_inicio_execucao
    tempo_medio_dia = float(np.mean(tempos_dias)) if tempos_dias else 0.0

    df_res = pd.DataFrame(resumo_dias)
    total_ops = total_w + total_l
    wr_geral = (total_w / total_ops * 100) if total_ops > 0 else 0.0
    pnl_total_usd = banca_atual - BANCA_INICIAL
    roi_periodo_pct = (pnl_total_usd / BANCA_INICIAL) * 100
    dias_verdes_df = df_res[df_res['var_usd'] > 0]
    dias_vermelhos_df = df_res[df_res['var_usd'] < 0]
    dias_zerados = int((df_res['var_usd'] == 0).sum())

    resumo_fe = resumir_falsas_entradas(falsas_entradas_todas)
    if SALVAR_JSON_FALSAS_ENTRADAS and falsas_entradas_todas:
        novos_json, total_json = salvar_registros_json(
            falsas_entradas_todas, CAMINHO_JSON_FALSAS_ENTRADAS, sobrescrever=LIMPAR_TELEMETRIA_ANTES_SIMULAR
        )
        print(f"\n💾 Histórico de falsas entradas salvo em '{os.path.basename(CAMINHO_JSON_FALSAS_ENTRADAS)}' ({total_json} registros)")

    if SALVAR_JSON_WINS and entradas_win_todas:
        novos_win, total_win = salvar_registros_json(
            entradas_win_todas, CAMINHO_JSON_WINS, sobrescrever=LIMPAR_TELEMETRIA_ANTES_SIMULAR
        )
        print(f"💾 Histórico de WINs salvo em '{os.path.basename(CAMINHO_JSON_WINS)}' ({total_win} registros)")

    if SALVAR_JSON_TELEMETRIA_CNN and telemetria_cnn_todas:
        novos_tel, total_tel = salvar_registros_json(
            telemetria_cnn_todas, CAMINHO_JSON_TELEMETRIA_CNN, sobrescrever=LIMPAR_TELEMETRIA_ANTES_SIMULAR
        )
        print(f"💾 Telemetria do backtest salva em '{os.path.basename(CAMINHO_JSON_TELEMETRIA_CNN)}' ({total_tel} registros | {total_sombras_near_miss} sombras)")

    if SALVAR_JSON_HEARTBEAT and heartbeats_todos:
        novos_hb, total_hb = salvar_registros_json(
            heartbeats_todos,
            CAMINHO_JSON_HEARTBEAT,
            sobrescrever=LIMPAR_TELEMETRIA_ANTES_SIMULAR,
            chave_unica_fn=lambda r: (r.get("grupo"), r.get("timeframe"), r.get("data_pregao")),
        )
        print(f"💓 Heartbeat diário salvo em '{os.path.basename(CAMINHO_JSON_HEARTBEAT)}' ({total_hb} pregões)")

    if SALVAR_CSV_RESUMO_DIARIO:
        salvar_resumo_diario_csv(df_res, CAMINHO_CSV_RESUMO_DIARIO)

    conf_media_win = float(np.mean([x["confianca"] for x in entradas_win_todas])) if entradas_win_todas else 0.0
    regimes_win = {}
    for w_item in entradas_win_todas:
        r_w = w_item.get("regime", "N/A")
        regimes_win[r_w] = regimes_win.get(r_w, 0) + 1

    print("\n" + "=" * 100)
    print(f" 🏆 CONSOLIDADO PORTFÓLIO ÚNICO — {' + '.join(ativos_lista)} [{MODO_TIMEFRAME} + M15 | MÃO FIXA ${VALOR_ENTRADA_FIXO_USD:.2f}]")
    print("=" * 100)
    print(
        f" • Cronômetro            : {inicio_relogio.strftime('%H:%M:%S')} → {fim_relogio.strftime('%H:%M:%S')} | "
        f"Total: {formatar_duracao(tempo_total)} (Treino: {formatar_duracao(tempo_treino_total)} | "
        f"Simulação: {formatar_duracao(tempo_simulacao_total)} | Média: {tempo_medio_dia:.1f}s/dia)"
    )
    print(f" • Pregões Simulados     : {len(df_res)} dias ({len(dias_verdes_df)} verdes / {len(dias_vermelhos_df)} vermelhos / {dias_zerados} sem entrada)")
    print(
        f" • Filtros (Not/Vies/ATR/Vol/Ex/Corpo/M15/Reg): {total_bloq_not} Notícias | {total_bloq_vies_not} ContraViés | "
        f"{total_bloq_atr} ATR | {total_bloq_alta_vol} AltaVol | {total_bloq_exaustao} Exaustão | "
        f"{total_bloq_corpo} Corpo | {total_bloq_macro_m15} M15 | {total_bloq_regime_piso} Piso"
    )
    print(f" • Labs Fase 1           : {total_sombras_near_miss} sinais SOMBRA gravados")
    print(f" • Drawdown Máximo       : -{max_dd_pct:.2f}%")
    for s, st in placar_por_ativo.items():
        ops_s = st['w'] + st['l']
        wr_s = (st['w'] / ops_s * 100) if ops_s > 0 else 0.0
        piso_s = ATIVOS_CARTEIRA[s].get('limiar_compra', LIMIAR_COMPRA_BASE) * 100.0
        print(f"   ↳ Ativo {s:<6} (piso {piso_s:.1f}%) : {st['w']:02d}W / {st['l']:02d}L ({wr_s:5.1f}% WR em {ops_s} ops)")
    print(f" • Placar Total Carteira : {total_w} WINs / {total_l} LOSSes ({wr_geral:.2f}% de assertividade)")
    print(f" • Comparativo WIN vs FE : WINs méd {conf_media_win:.1f}% {regimes_win} | FEs méd {resumo_fe['conviccao_media']:.1f}% {resumo_fe['por_regime']}")
    print(f" • Motivos de Erro (FE)  : {resumo_fe['por_motivo']}")
    print(f" • FE por Ativo / Hora    : {resumo_fe['por_ativo']} | Horas: {resumo_fe['por_hora']} | >=68%: {resumo_fe['alta_conviccao_68_mais']}")
    if not dias_verdes_df.empty:
        print(f" • Dias Verdes (WIN)     : {len(dias_verdes_df)} dias | Média {dias_verdes_df['var_usd'].mean():+.2f}$ ({dias_verdes_df['var_pct'].mean():+.2f}%) | Datas: {', '.join(dias_verdes_df['data'].tolist())}")
    if not dias_vermelhos_df.empty:
        print(f" • Dias Vermelhos (LOSS) : {len(dias_vermelhos_df)} dias | Média {dias_vermelhos_df['var_usd'].mean():+.2f}$ ({dias_vermelhos_df['var_pct'].mean():+.2f}%)")
    print(f" • Melhor / Pior Dia     : {df_res['var_pct'].max():+.2f}% / {df_res['var_pct'].min():+.2f}%")
    print(f" • Banca Inicial         : ${BANCA_INICIAL:.2f}")
    print(f" • Banca Final           : ${banca_atual:.2f} ({pnl_total_usd:+.2f}$ | {roi_periodo_pct:+.2f}% no período)")
    print("=" * 100)