import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

import json
import time
import datetime
import numpy as np
import pandas as pd
import MetaTrader5 as mt5
from RoteadorPortfolio import RoteadorPortfolio

# =====================================================================
# ⚙️ CONFIGURAÇÕES DE EXECUÇÃO AO VIVO (PORTFÓLIO ÚNICO / 4 ATIVOS)
# =====================================================================
ATIVOS_CARTEIRA = {
    "EURUSD": {
        "usar_macro": True,
        "ancoras": ("GBPUSD", "USDJPY"),
        "limiar_compra": 0.745,
        "limiar_venda": 0.255,
        "horas_bloqueadas": (12, 13),
        "dist_sma21_max": 0.0008,
        "atr_ratio_min": 0.92,
        "spread_max_pontos": 18,
    },
    "AUDUSD": {
        "usar_macro": True,
        "ancoras": ("EURUSD", "USDJPY"),
        "limiar_compra": 0.680,
        "limiar_venda": 0.320,
        "horas_bloqueadas": (13,),
        "dist_sma21_max": 0.0010,
        "atr_ratio_min": 0.85,
        "spread_max_pontos": 20,
    },
    "GBPUSD": {
        "usar_macro": True,
        "ancoras": ("EURUSD", "USDJPY"),
        "limiar_compra": 0.690,
        "limiar_venda": 0.310,
        "horas_bloqueadas": (12, 13),
        "dist_sma21_max": 0.0010,
        "atr_ratio_min": 0.85,
        "spread_max_pontos": 20,
    },
    "USDJPY": {
        "usar_macro": True,
        "ancoras": ("EURUSD", "GBPUSD"),
        "limiar_compra": 0.715,
        "limiar_venda": 0.285,
        "horas_bloqueadas": (13,),
        "dist_sma21_max": 0.0012,
        "atr_ratio_min": 0.85,
        "spread_max_pontos": 18,
    },
}

ATIVOS = list(ATIVOS_CARTEIRA.keys())

HORA_TREINO = datetime.time(8, 30, 0)       # Treina às 08:30 (Brasília)
HORA_INICIO_OPS = datetime.time(9, 0, 0)    # Abre operações às 09:00 (Brasília)
HORA_FIM_OPS = datetime.time(15, 30, 0)     # Encerra novas entradas às 15:30 (Brasília)

NUM_VELAS_TREINO = 12000
MIN_VELAS_TREINO = 7500
HORIZONTE_VELAS = 6                         # 6 velas M5 = 30 minutos de expiração
MINUTOS_EXPIRACAO = 5 * HORIZONTE_VELAS
ATRASO_SYNC_VELA_SEG = 6.0  # Antes: 2.5 (garante que os 4 pares fechem o candle M5 antes da seleção)

# Spread Guard ao vivo (pontos MT5)
ATIVAR_SPREAD_GUARD = True
SPREAD_MAX_PONTOS_PADRAO = 20

# Filtros de liquidez, horário e anti-exaustão calibrados
FILTRAR_ALTA_VOLATILIDADE_ENTRADA = True
HORAS_ALTA_LIQUIDEZ_BRT = (9, 10, 11, 12, 14, 15)
HORAS_BLOQUEADAS_BRT = (13,)
ATR_RATIO_MIN_ALTA_VOL = 0.85

FILTRAR_EXAUSTAO_ENTRADA = True
RSI_MIN_ENTRADA = 30.0
RSI_MAX_ENTRADA = 70.0
DIST_SMA21_MAX_ABS = 0.0012
CONFIANCA_MAX_TETO = 76.5

# Penalidades de regime sincronizadas com o backtest vencedor
BONUS_PISO_REGIME_MODERADO_PCT = 3.0
BONUS_PISO_REGIME_LATERAL_PCT = 5.0

# Limiares fallback e controles diários sincronizados com o simulador
LIMIAR_COMPRA_BASE = 0.660
LIMIAR_VENDA_BASE = 0.340
MAX_ENTRADAS_DIA_TETO = 10
MAX_LOSSES_ABSOLUTOS_DIA = 4
MAX_LOSSES_SEGUIDOS_ATIVO = 2
PENALIDADE_LOSS_ATIVO = 2.5
ESCALONAMENTO_LOSS_DIA = 1.5
COOLDOWN_POS_LOSS_MIN = 15

# Banca ÚNICA ($100.00) e mão FIXA em dólar ($2.00 por entrada / $10.00 loss máx dia)
BANCA_INICIAL = 100.0
LOSS_MAXIMO_DIA_USD = 10.0
VALOR_ENTRADA_FIXO_USD = 2.0
PAYOUT_OP = 0.85

# Coleta de sinais sombra enquanto há trade real aberto
GRAVAR_SINAIS_SOMBRA = True

# Parâmetros alinhados com RoteadorPortfolio e FiltroNoticias
ATIVAR_NOTICIAS = True
NOTICIAS_ANTES_MIN = 30
NOTICIAS_DEPOIS_MIN = 30
BLOQUEAR_FERIADOS_NOTICIAS = True
INCLUIR_FERIADOS_OFICIAIS = True
INTERVALO_SYNC_NOTICIAS_SEG = 4 * 3600      # Evita HTTP 429 respeitando o cache local de 4h
CAMINHO_CSV_NOTICIAS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "historico_noticias.csv")
ATIVAR_FILTRO_9H = True
BONUS_CONV_9H = 1.0
ATIVAR_FILTRO_FALSAS_ENTRADAS = True
MIN_FALSAS_PARA_CAUTELA = 2
BONUS_CONV_FALSAS_ENTRADAS = 1.0

DIRETORIO_ATUAL = os.path.dirname(os.path.abspath(__file__))

ARQUIVO_SAIDA = os.path.join(DIRETORIO_ATUAL, "teste_palpites_multi.csv")
SALVAR_JSON_ESTADO = True
ARQUIVO_ESTADO_JSON = os.path.join(DIRETORIO_ATUAL, "estado_sessao_multi.json")
SALVAR_JSON_TELEMETRIA_LIVE = True


def classificar_sessao_brt(dt_brt):
    hora = dt_brt.hour if dt_brt is not None else -1
    if 9 <= hora <= 11:
        return "MANHA_LONDRES_NY"
    if 12 <= hora <= 15:
        return "SOBREPOSICAO_NY_TARDE"
    return "FORA_JANELA_PRINCIPAL"


def aguardar_horario(alvo_time, label):
    agora = datetime.datetime.now()
    alvo_dt = datetime.datetime.combine(agora.date(), alvo_time)

    if agora >= alvo_dt:
        print(f"⚡ Horário {alvo_time.strftime('%H:%M:%S')} ({label}) já atingido. Executando imediatamente!")
        return

    segundos_restantes = (alvo_dt - agora).total_seconds()
    minutos_restantes = int(segundos_restantes // 60)
    print(f"⏰ DESPERTADOR ATIVADO [{' + '.join(ATIVOS)}]!")
    print(f"💤 Em espera... Despertará às {alvo_time.strftime('%H:%M:%S')} (faltam aprox. {minutos_restantes} minutos).\n")

    while datetime.datetime.now() < alvo_dt:
        time.sleep(1)

    print(f"🔔 DESPERTOU! [{datetime.datetime.now().strftime('%H:%M:%S')}] Iniciando a rotina...\n")


def obter_spread_atual_pontos(simbolo):
    """Lê o spread atual em pontos diretamente do MetaTrader 5 (com MT5 já inicializado)."""
    info_sym = mt5.symbol_info(simbolo)
    if info_sym is not None and getattr(info_sym, "spread", None) is not None:
        return int(info_sym.spread)
    tick = mt5.symbol_info_tick(simbolo)
    if info_sym is not None and tick is not None and info_sym.point > 0:
        return int(round((tick.ask - tick.bid) / info_sym.point))
    return None


def calcular_indicadores_regime_vela(df_m5_raw, periodo=14, janela_media=100):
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

    sma21 = close.rolling(window=21, min_periods=21).mean()
    dist_sma21 = (close - sma21) / (sma21 + 1e-10)
    slope_sma21 = (sma21 - sma21.shift(3)) / (sma21.shift(3) + 1e-10)

    delta = close.diff()
    gain = delta.where(delta > 0, 0.0).rolling(window=14, min_periods=14).mean()
    loss = (-delta.where(delta < 0, 0.0)).rolling(window=14, min_periods=14).mean()
    rs = gain / (loss + 1e-10)
    rsi = 100.0 - (100.0 / (1.0 + rs))

    ultimo_idx = len(df_m5_raw) - 1
    return {
        "atr": float(atr.iloc[ultimo_idx]) if ultimo_idx >= 0 else np.nan,
        "atr_ratio": float(atr_ratio.iloc[ultimo_idx]) if ultimo_idx >= 0 else np.nan,
        "dist_sma21": float(dist_sma21.iloc[ultimo_idx]) if ultimo_idx >= 0 else np.nan,
        "slope_sma21": float(slope_sma21.iloc[ultimo_idx]) if ultimo_idx >= 0 else np.nan,
        "rsi": float(rsi.iloc[ultimo_idx]) if ultimo_idx >= 0 else np.nan,
        "preco_atual": float(close.iloc[ultimo_idx]) if ultimo_idx >= 0 else np.nan,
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


def montar_candidatos_portfolio(roteador, simbolos_novos, velas_fechadas, estado, agora_dt):
    candidatos = []
    mapa_regimes = {}
    motivos_descarte = {}
    simbolos_processados = []

    for simbolo in simbolos_novos:
        ts_vela = int(velas_fechadas[simbolo]['time'])
        cfg_ativo = ATIVOS_CARTEIRA.get(simbolo, {})
        horas_bloq_ativo = cfg_ativo.get("horas_bloqueadas", HORAS_BLOQUEADAS_BRT)

        if agora_dt.hour in horas_bloq_ativo:
            estado[simbolo]["ultima_vela"] = ts_vela
            simbolos_processados.append(simbolo)
            motivos_descarte[simbolo] = f"HoraBloqueada({agora_dt.hour}h)"
            continue

        if simbolo not in roteador.carteira:
            estado[simbolo]["ultima_vela"] = ts_vela
            simbolos_processados.append(simbolo)
            continue
        if simbolo not in roteador.modelos:
            estado[simbolo]["ultima_vela"] = ts_vela
            simbolos_processados.append(simbolo)
            motivos_descarte[simbolo] = "SemModelo"
            continue
        if simbolo in roteador.ativos_quarentena_dia:
            estado[simbolo]["ultima_vela"] = ts_vela
            simbolos_processados.append(simbolo)
            motivos_descarte[simbolo] = "Quarentena"
            continue

        prox_lib = estado[simbolo].get("proxima_liberada_brt")
        if prox_lib is not None and agora_dt < prox_lib:
            estado[simbolo]["ultima_vela"] = ts_vela
            simbolos_processados.append(simbolo)
            rest_min = max(1, int((prox_lib - agora_dt).total_seconds() // 60))
            motivos_descarte[simbolo] = f"Cooldown({rest_min}m)"
            continue

        coletor = roteador.coletores.get(simbolo)
        if coletor is None:
            estado[simbolo]["ultima_vela"] = ts_vela
            simbolos_processados.append(simbolo)
            motivos_descarte[simbolo] = "SemColetor"
            continue

        # Spread Guard ao vivo (verifica antes de processar CNN)
        spread_atual = obter_spread_atual_pontos(simbolo)
        spread_limite = int(cfg_ativo.get("spread_max_pontos", SPREAD_MAX_PONTOS_PADRAO))
        if ATIVAR_SPREAD_GUARD and spread_atual is not None and spread_atual > spread_limite:
            estado[simbolo]["ultima_vela"] = ts_vela
            simbolos_processados.append(simbolo)
            motivos_descarte[simbolo] = f"SpreadAlto({spread_atual}>{spread_limite}pts)"
            continue

        rates_m5 = mt5.copy_rates_from_pos(simbolo, mt5.TIMEFRAME_M5, 1, 220)
        rates_m1 = mt5.copy_rates_from_pos(simbolo, mt5.TIMEFRAME_M1, 1, 1100)
        rates_m10 = mt5.copy_rates_from_pos(simbolo, mt5.TIMEFRAME_M10, 1, 150)

        # Não avança ultima_vela se o servidor MT5 ainda estiver sincronizando o tick do candle
        if rates_m5 is None or rates_m1 is None or rates_m10 is None:
            motivos_descarte[simbolo] = "AguardandoTickMT5"
            continue

        rates_externos = {}
        usar_macro = roteador.carteira[simbolo]["usar_macro"]
        ancoras = getattr(coletor, "ativos_macro_ativos", None) or roteador.carteira[simbolo]["ancoras"]
        if usar_macro and ancoras:
            ok_ext = True
            for ativo_ext in ancoras:
                r_ext = mt5.copy_rates_from_pos(ativo_ext, mt5.TIMEFRAME_M5, 1, 240)
                if r_ext is None:
                    ok_ext = False
                    break
                rates_externos[ativo_ext] = r_ext
            if not ok_ext:
                motivos_descarte[simbolo] = "AguardandoMacroMT5"
                continue

        # Dados completos obtidos: confirma leitura desta vela para não repetir no ciclo seguinte
        estado[simbolo]["ultima_vela"] = ts_vela
        simbolos_processados.append(simbolo)

        df_m5_raw = pd.DataFrame(rates_m5)
        info_vela = calcular_indicadores_regime_vela(df_m5_raw)
        atr_r = info_vela.get("atr_ratio", np.nan)
        atr_min_ativo = float(cfg_ativo.get("atr_ratio_min", ATR_RATIO_MIN_ALTA_VOL))
        dist_max_ativo = float(cfg_ativo.get("dist_sma21_max", DIST_SMA21_MAX_ABS))

        em_hora_liq = agora_dt.hour in HORAS_ALTA_LIQUIDEZ_BRT
        em_atr_alta_vol = (not np.isnan(atr_r)) and (atr_r >= atr_min_ativo)
        if FILTRAR_ALTA_VOLATILIDADE_ENTRADA and not (em_hora_liq and em_atr_alta_vol):
            motivos_descarte[simbolo] = f"BaixaLiq/ATR({atr_r:.2f})" if not np.isnan(atr_r) else "ForaJanelaLiq"
            continue

        if FILTRAR_EXAUSTAO_ENTRADA:
            rsi_val = info_vela.get("rsi", np.nan)
            dist_val = info_vela.get("dist_sma21", np.nan)
            if np.isnan(rsi_val) or not (RSI_MIN_ENTRADA <= rsi_val <= RSI_MAX_ENTRADA):
                motivos_descarte[simbolo] = f"ExaustaoRSI({rsi_val:.1f})" if not np.isnan(rsi_val) else "RSI_NaN"
                continue
            if np.isnan(dist_val) or abs(dist_val) > dist_max_ativo:
                motivos_descarte[simbolo] = f"EsticadoSMA({dist_val:.5f})" if not np.isnan(dist_val) else "SMA_NaN"
                continue

        lim_ativo = float(cfg_ativo.get("limiar_compra", LIMIAR_COMPRA_BASE))
        regime, cota_mkt, conv_min_mkt = avaliar_regime_mercado(info_vela, lim_ativo)

        if (roteador.wins_dia + roteador.losses_dia) >= cota_mkt:
            motivos_descarte[simbolo] = f"CotaRegime({regime}:{cota_mkt})"
            continue

        janela = roteador.montar_janela_ao_vivo(
            simbolo=simbolo,
            rates_m5=rates_m5,
            rates_m1=rates_m1,
            rates_m10=rates_m10,
            rates_externos=rates_externos,
        )
        if janela is None:
            motivos_descarte[simbolo] = "JanelaInvalida"
            continue

        info_vela["spread_pontos"] = spread_atual
        mapa_regimes[simbolo] = (regime, cota_mkt, conv_min_mkt, info_vela)
        candidatos.append({
            "simbolo": simbolo,
            "janela": janela,
            "atr_ratio": atr_r,
            "preco_entrada": info_vela["preco_atual"],
            "regime": regime,
            "conv_min_mkt": conv_min_mkt,
            "info_vela": info_vela,
            "spread_pontos": spread_atual,
        })

    return candidatos, mapa_regimes, motivos_descarte, simbolos_processados


def diagnosticar_candidatos_portfolio(roteador, candidatos, agora_dt, motivos_descarte):
    """Registra no log por que cada candidato apto não passou nos filtros do roteador."""
    extra_filtros = roteador.acrescimo_conviccao_9h(agora_dt) + roteador.acrescimo_conviccao_falsas_entradas(agora_dt)

    for item in candidatos:
        simbolo = item["simbolo"]
        if simbolo in motivos_descarte:
            continue

        lim_compra_ativo, lim_venda_ativo = roteador.obter_limiares_ativo(simbolo)
        conf_min_ativo = max(lim_compra_ativo, 1.0 - lim_venda_ativo) * 100.0

        prob_bruta = float(roteador.modelos[simbolo].prever_proxima_vela(item["janela"]))
        if prob_bruta >= 0.5:
            direcao = "C"
            confianca = prob_bruta * 100.0
        else:
            direcao = "V"
            confianca = (1.0 - prob_bruta) * 100.0

        piso_base = max(
            conf_min_ativo + extra_filtros,
            item["conv_min_mkt"] + (roteador.losses_dia * ESCALONAMENTO_LOSS_DIA) + extra_filtros,
        )

        if prob_bruta < lim_compra_ativo and prob_bruta > lim_venda_ativo:
            motivos_descarte[simbolo] = f"Neutro({direcao}:{confianca:.1f}%<{piso_base:.1f}%)"
            continue

        if confianca < piso_base:
            motivos_descarte[simbolo] = f"Piso({direcao}:{confianca:.1f}%<{piso_base:.1f}%)"
            continue

        if confianca > CONFIANCA_MAX_TETO:
            motivos_descarte[simbolo] = f"TetoConf({direcao}:{confianca:.1f}%>{CONFIANCA_MAX_TETO:.1f}%)"
            continue

        if roteador.ativar_noticias:
            fn = roteador.filtros_noticias.get(simbolo)
            if fn is not None and roteador._noticia_bloqueia(fn, agora_dt):
                motivos_descarte[simbolo] = "Noticia/Feriado"
                continue

        atr_ratio = item.get("atr_ratio", np.nan)
        if roteador.ativar_atr_guard and not np.isnan(atr_ratio):
            if atr_ratio < roteador.atr_ratio_min or atr_ratio > roteador.atr_ratio_max:
                motivos_descarte[simbolo] = f"ATR({atr_ratio:.2f})"
                continue

        motivos_descarte[simbolo] = f"FiltroDir/Rank({direcao}:{confianca:.1f}%)"


def salvar_palpite_csv(nome_grupo, simbolo, dt_local, dt_base_mt5, dt_prevista_mt5, dt_expiracao_mt5, preco_base, direcao, confianca, regime, spread_pontos=None, status_execucao="EXECUTADO"):
    novo_registro = pd.DataFrame([{
        "grupo": nome_grupo,
        "status_execucao": status_execucao,
        "ativo": simbolo,
        "regime": regime,
        "horario_local_brt": dt_local.strftime("%Y-%m-%d %H:%M:%S"),
        "horario_vela_base": dt_base_mt5.strftime("%Y-%m-%d %H:%M:%S"),
        "horario_vela_prevista": dt_prevista_mt5.strftime("%Y-%m-%d %H:%M:%S"),
        "horario_expiracao": dt_expiracao_mt5.strftime("%Y-%m-%d %H:%M:%S"),
        "preco_base": preco_base,
        "spread_pontos": spread_pontos,
        "direcao_prevista": direcao,
        "confianca": round(confianca, 2)
    }])

    escrever_cabecalho = not os.path.exists(ARQUIVO_SAIDA)
    novo_registro.to_csv(ARQUIVO_SAIDA, mode='a', header=escrever_cabecalho, index=False)


def salvar_telemetria_live_json(roteador, registro):
    if not SALVAR_JSON_TELEMETRIA_LIVE:
        return
    roteador.repo_telemetria.salvar_operacao_live(registro)


def _sanitizar_info_op(info_op):
    if not isinstance(info_op, dict):
        return {}
    limpo = {}
    for k, v in info_op.items():
        if v is None or (isinstance(v, float) and np.isnan(v)):
            limpo[k] = None
        elif isinstance(v, (np.floating, float)):
            limpo[k] = float(v)
        elif isinstance(v, (np.integer, int)):
            limpo[k] = int(v)
        else:
            limpo[k] = v
    return limpo


def salvar_estado_json(estado, status_sessao, roteador, banca_atual, loss_acumulado_dia, operacoes_pendentes):
    estado_ativos = {}
    for simbolo, st in estado.items():
        prox = st.get("proxima_liberada_brt")
        piso_s = ATIVOS_CARTEIRA.get(simbolo, {}).get("limiar_compra", LIMIAR_COMPRA_BASE) * 100.0
        estado_ativos[simbolo] = {
            "piso_pct": round(piso_s, 1),
            "ultima_vela": st.get("ultima_vela"),
            "proxima_liberada_brt": prox.isoformat() if isinstance(prox, datetime.datetime) else prox,
            "ops_hoje": st.get("ops_hoje", 0),
        }

    pendentes_serializadas = []
    for op in operacoes_pendentes:
        pendentes_serializadas.append({
            "status_execucao": op["status_execucao"],
            "simbolo": op["simbolo"],
            "direcao_curta": op["direcao_curta"],
            "confianca": round(float(op["confianca"]), 2),
            "prob_bruta": float(op["prob_bruta"]) if op.get("prob_bruta") is not None else None,
            "piso_efetivo": round(float(op["piso_efetivo"]), 2),
            "regime_op": op["regime_op"],
            "info_op": _sanitizar_info_op(op.get("info_op")),
            "preco_in": float(op["preco_in"]),
            "spread_pontos": op.get("spread_pontos"),
            "tempo_execucao_ms": op.get("tempo_execucao_ms"),
            "valor_trade": float(op.get("valor_trade", 0.0)),
            "dt_abertura_brt": op["dt_abertura_brt"].isoformat(),
            "dt_exp_brt": op["dt_exp_brt"].isoformat(),
        })

    payload = {
        "data_sessao": datetime.date.today().isoformat(),
        "status": status_sessao,
        "modo_carteira": "PORTFOLIO_UNICO",
        "banca_inicial": round(float(BANCA_INICIAL), 2),
        "banca_atual": round(float(banca_atual), 2),
        "mao_fixa_usd": round(float(VALOR_ENTRADA_FIXO_USD), 2),
        "loss_maximo_dia_usd": round(float(LOSS_MAXIMO_DIA_USD), 2),
        "loss_acumulado_dia_usd": round(float(loss_acumulado_dia), 2),
        "dist_sma21_max_abs": DIST_SMA21_MAX_ABS,
        "horas_bloqueadas_brt": list(HORAS_BLOQUEADAS_BRT),
        "operacoes_pendentes": pendentes_serializadas,
        "placar_portfolio": {
            "ativos": list(roteador.carteira.keys()),
            "wins_dia": roteador.wins_dia,
            "losses_dia": roteador.losses_dia,
            "ops_dia": roteador.ops_dia,
            "losses_seguidos_por_ativo": dict(roteador.losses_seguidos_por_ativo),
            "bloq_noticias_dia": roteador.bloq_noticias_dia,
            "bloq_atr_dia": roteador.bloq_atr_dia,
            "quarentena": sorted(list(roteador.ativos_quarentena_dia)),
        },
        "atualizado_em": datetime.datetime.now().isoformat(),
        "estado_ativos": estado_ativos,
    }

    with open(ARQUIVO_ESTADO_JSON, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)


def restaurar_estado_do_dia(roteador, estado):
    """Crash Recovery: restaura placar, perdas acumuladas, cooldowns, quarentena e operações em aberto."""
    if not SALVAR_JSON_ESTADO or not os.path.exists(ARQUIVO_ESTADO_JSON):
        return BANCA_INICIAL, 0.0, [], False

    try:
        with open(ARQUIVO_ESTADO_JSON, "r", encoding="utf-8") as f:
            dados = json.load(f)
    except (json.JSONDecodeError, OSError):
        return BANCA_INICIAL, 0.0, [], False

    if dados.get("data_sessao") != datetime.date.today().isoformat():
        return BANCA_INICIAL, 0.0, [], False

    banca_restaurada = float(dados.get("banca_atual", BANCA_INICIAL))
    loss_restaurado = float(dados.get("loss_acumulado_dia_usd", 0.0))

    placar = dados.get("placar_portfolio", {})
    roteador.wins_dia = int(placar.get("wins_dia", 0))
    roteador.losses_dia = int(placar.get("losses_dia", 0))
    roteador.ops_dia = int(placar.get("ops_dia", roteador.wins_dia + roteador.losses_dia))
    roteador.bloq_noticias_dia = int(placar.get("bloq_noticias_dia", 0))
    roteador.bloq_atr_dia = int(placar.get("bloq_atr_dia", 0))

    seq_salva = placar.get("losses_seguidos_por_ativo", {})
    if isinstance(seq_salva, dict):
        for sym, qtd in seq_salva.items():
            roteador.losses_seguidos_por_ativo[sym] = int(qtd)

    for sym_q in placar.get("quarentena", []):
        roteador.ativos_quarentena_dia.add(sym_q)

    est_ativos = dados.get("estado_ativos", {})
    if isinstance(est_ativos, dict):
        for sym, st_salvo in est_ativos.items():
            if sym not in estado or not isinstance(st_salvo, dict):
                continue
            estado[sym]["ultima_vela"] = st_salvo.get("ultima_vela")
            estado[sym]["ops_hoje"] = int(st_salvo.get("ops_hoje", 0))
            prox_iso = st_salvo.get("proxima_liberada_brt")
            if isinstance(prox_iso, str) and prox_iso:
                try:
                    estado[sym]["proxima_liberada_brt"] = datetime.datetime.fromisoformat(prox_iso)
                except ValueError:
                    estado[sym]["proxima_liberada_brt"] = None

    pendentes_restauradas = []
    for item in dados.get("operacoes_pendentes", []):
        if not isinstance(item, dict) or "dt_exp_brt" not in item or "dt_abertura_brt" not in item:
            continue
        try:
            dt_ab = datetime.datetime.fromisoformat(item["dt_abertura_brt"])
            dt_ex = datetime.datetime.fromisoformat(item["dt_exp_brt"])
        except ValueError:
            continue

        info_raw = item.get("info_op") if isinstance(item.get("info_op"), dict) else {}
        info_op = {
            "atr_ratio": float(info_raw["atr_ratio"]) if info_raw.get("atr_ratio") is not None else np.nan,
            "dist_sma21": float(info_raw["dist_sma21"]) if info_raw.get("dist_sma21") is not None else np.nan,
            "rsi": float(info_raw["rsi"]) if info_raw.get("rsi") is not None else np.nan,
        }

        pendentes_restauradas.append({
            "status_execucao": item.get("status_execucao", "EXECUTADO"),
            "simbolo": item["simbolo"],
            "direcao_curta": item["direcao_curta"],
            "confianca": float(item["confianca"]),
            "prob_bruta": item.get("prob_bruta"),
            "piso_efetivo": float(item.get("piso_efetivo", 0.0)),
            "regime_op": item.get("regime_op", "DESCONHECIDO"),
            "info_op": info_op,
            "preco_in": float(item["preco_in"]),
            "spread_pontos": item.get("spread_pontos"),
            "tempo_execucao_ms": item.get("tempo_execucao_ms"),
            "valor_trade": float(item.get("valor_trade", VALOR_ENTRADA_FIXO_USD)),
            "dt_abertura_brt": dt_ab,
            "dt_exp_brt": dt_ex,
        })

    return banca_restaurada, loss_restaurado, pendentes_restauradas, True


def avaliar_resultado_expiracao(simbolo, direcao_curta, preco_in):
    for _ in range(3):
        if mt5.initialize():
            tick = mt5.symbol_info_tick(simbolo)
            mt5.shutdown()
            if tick is not None:
                preco_out = float(tick.bid if direcao_curta == "COMPRAR" else tick.ask)
                if preco_out == preco_in:
                    return False, preco_out
                subiu = preco_out > preco_in
                acertou = (subiu and direcao_curta == "COMPRAR") or (not subiu and direcao_curta == "VENDER")
                return acertou, preco_out
        time.sleep(1)
    return None, None


def _montar_registro_telemetria(
    op,
    resultado_str,
    preco_out,
    var_pips,
    pnl_usd,
    motivo_bloqueio=None,
):
    info_op = op["info_op"]
    dt_abertura_brt = op["dt_abertura_brt"]
    prob_bruta = op["prob_bruta"]
    return {
        "grupo": "PORTFOLIO_UNICO_LIVE",
        "status_execucao": op["status_execucao"],
        "data_pregao": dt_abertura_brt.strftime("%Y-%m-%d"),
        "horario_brt": dt_abertura_brt.strftime("%H:%M"),
        "hora_cheia": str(dt_abertura_brt.hour),
        "sessao_mercado": classificar_sessao_brt(dt_abertura_brt),
        "simbolo": op["simbolo"],
        "direcao": op["direcao_curta"],
        "resultado": resultado_str,
        "confianca": round(op["confianca"], 2),
        "prob_bruta": round(float(prob_bruta), 6) if prob_bruta is not None else None,
        "piso_usado": round(op["piso_efetivo"], 2),
        "regime": op["regime_op"],
        "spread_pontos": op.get("spread_pontos"),
        "tempo_execucao_ms": op.get("tempo_execucao_ms"),
        "atr_ratio": round(float(info_op["atr_ratio"]), 4) if not np.isnan(info_op["atr_ratio"]) else None,
        "dist_sma21": round(float(info_op["dist_sma21"]), 6) if not np.isnan(info_op["dist_sma21"]) else None,
        "rsi": round(float(info_op["rsi"]), 2) if not np.isnan(info_op["rsi"]) else None,
        "preco_entrada": op["preco_in"],
        "preco_saida": preco_out,
        "variacao_pips": round(var_pips, 2) if var_pips is not None else None,
        "pnl_usd": pnl_usd,
        "motivo_bloqueio": motivo_bloqueio,
    }


def processar_expiracoes_pendentes(operacoes_pendentes, agora_dt, roteador, estado, banca_atual, loss_acumulado_dia):
    """Liquida operações reais e sinais sombra que já atingiram a expiração sem travar o loop M5."""
    ainda_abertas = []
    houve_atualizacao = False

    for op in operacoes_pendentes:
        if agora_dt < op["dt_exp_brt"]:
            ainda_abertas.append(op)
            continue

        houve_atualizacao = True
        simbolo_op = op["simbolo"]
        direcao_curta = op["direcao_curta"]
        preco_in = op["preco_in"]
        confianca = op["confianca"]
        prob_bruta = op["prob_bruta"]
        regime_op = op["regime_op"]
        dt_abertura_brt = op["dt_abertura_brt"]
        eh_real = op["status_execucao"] == "EXECUTADO"

        acertou, preco_out = avaliar_resultado_expiracao(simbolo_op, direcao_curta, preco_in)
        pip = 0.01 if "JPY" in simbolo_op else 0.0001
        var_pips = (((preco_out - preco_in) if direcao_curta == "COMPRAR" else (preco_in - preco_out)) / pip) if preco_out is not None else None

        if not eh_real:
            if acertou is not None:
                pnl_teorico = round(VALOR_ENTRADA_FIXO_USD * PAYOUT_OP, 2) if acertou else round(-VALOR_ENTRADA_FIXO_USD, 2)
                registro_sombra = _montar_registro_telemetria(
                    op=op,
                    resultado_str="WIN" if acertou else "LOSS",
                    preco_out=preco_out,
                    var_pips=var_pips,
                    pnl_usd=pnl_teorico,
                )
                salvar_telemetria_live_json(roteador, registro_sombra)
                tag_sombra = "✅" if acertou else "❌"
                print(f"👻 [SOMBRA | {simbolo_op}] Expirou {tag_sombra} ({direcao_curta} {confianca:.1f}% | {preco_in:.5f} -> {preco_out:.5f} | {var_pips:+.1f} pips)")
            continue

        valor_trade = op["valor_trade"]
        if acertou is not None:
            meta_loss = None if acertou else {
                "direcao": direcao_curta,
                "confianca": confianca,
                "prob_bruta": prob_bruta,
                "regime": regime_op,
                "dt_brt": dt_abertura_brt,
                "preco_entrada": preco_in,
                "preco_saida": preco_out,
            }
            quarentena = roteador.registrar_resultado(simbolo_op, acertou, meta_falsa_entrada=meta_loss)
            pnl_op = round(valor_trade * PAYOUT_OP, 2) if acertou else round(-valor_trade, 2)

            registro_real = _montar_registro_telemetria(
                op=op,
                resultado_str="WIN" if acertou else "LOSS",
                preco_out=preco_out,
                var_pips=var_pips,
                pnl_usd=pnl_op,
            )
            salvar_telemetria_live_json(roteador, registro_real)

            if acertou:
                lucro_usd = valor_trade * PAYOUT_OP
                banca_atual += lucro_usd
                loss_acumulado_dia = max(0.0, loss_acumulado_dia - lucro_usd)
                estado[simbolo_op]["proxima_liberada_brt"] = agora_dt
                print(f"\n✅ [PORTFOLIO_UNICO | {simbolo_op}] WIN (+${lucro_usd:.2f} | {preco_in:.5f} -> {preco_out:.5f} | {var_pips:+.1f} pips) | Banca: ${banca_atual:.2f} | Placar: {roteador.wins_dia}W/{roteador.losses_dia}L\n")
            else:
                banca_atual -= valor_trade
                loss_acumulado_dia += valor_trade
                estado[simbolo_op]["proxima_liberada_brt"] = agora_dt + datetime.timedelta(minutes=COOLDOWN_POS_LOSS_MIN)
                tag_q = " [QUARENTENA]" if quarentena else ""
                print(f"\n❌ [PORTFOLIO_UNICO | {simbolo_op}] LOSS (-${valor_trade:.2f} | {preco_in:.5f} -> {preco_out:.5f} | {var_pips:+.1f} pips){tag_q} | Loss Dia: ${loss_acumulado_dia:.2f}/${LOSS_MAXIMO_DIA_USD:.2f} | Banca: ${banca_atual:.2f}\n")
        else:
            meta_falha = {
                "direcao": direcao_curta,
                "confianca": confianca,
                "prob_bruta": prob_bruta,
                "regime": regime_op,
                "dt_brt": dt_abertura_brt,
                "preco_entrada": preco_in,
                "preco_saida": None,
            }
            quarentena = roteador.registrar_resultado(simbolo_op, False, meta_falsa_entrada=meta_falha)
            banca_atual -= valor_trade
            loss_acumulado_dia += valor_trade
            estado[simbolo_op]["proxima_liberada_brt"] = agora_dt + datetime.timedelta(minutes=COOLDOWN_POS_LOSS_MIN)

            registro_falha = _montar_registro_telemetria(
                op=op,
                resultado_str="LOSS",
                preco_out=None,
                var_pips=None,
                pnl_usd=round(-valor_trade, 2),
                motivo_bloqueio="FALHA_TICK_EXPIRACAO",
            )
            salvar_telemetria_live_json(roteador, registro_falha)

            tag_q = " [QUARENTENA]" if quarentena else ""
            print(f"\n⚠️ [PORTFOLIO_UNICO | {simbolo_op}] Falha ao ler tick; LOSS (-${valor_trade:.2f}) contabilizado{tag_q} | Loss Dia: ${loss_acumulado_dia:.2f}/${LOSS_MAXIMO_DIA_USD:.2f}\n")

    return ainda_abertas, banca_atual, loss_acumulado_dia, houve_atualizacao


def preparar_roteador_portfolio():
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
        bloquear_feriados=BLOQUEAR_FERIADOS_NOTICIAS,
        incluir_feriados_oficiais=INCLUIR_FERIADOS_OFICIAIS,
        caminho_csv_noticias=CAMINHO_CSV_NOTICIAS,
        atr_ratio_min=ATR_RATIO_MIN_ALTA_VOL,
        ativar_filtro_falsas_entradas=ATIVAR_FILTRO_FALSAS_ENTRADAS,
        min_falsas_para_cautela=MIN_FALSAS_PARA_CAUTELA,
        bonus_conv_falsa_entrada=BONUS_CONV_FALSAS_ENTRADAS,
        ativar_filtro_9h=ATIVAR_FILTRO_9H,
        bonus_conv_9h=BONUS_CONV_9H,
        horizonte_velas=HORIZONTE_VELAS,
        modo_live=True,
    )
    roteador.preparar_execucao_live(bloquear_feriados=BLOQUEAR_FERIADOS_NOTICIAS)
    return roteador


def sincronizar_noticias_portfolio(roteador):
    """Atualiza o feed usando o cache compartilhado sem disparar HTTP 429 em rajada."""
    if not ATIVAR_NOTICIAS:
        return
    for fn in roteador.filtros_noticias.values():
        if hasattr(fn, "carregar_feed_ao_vivo"):
            fn.carregar_feed_ao_vivo(forcar_atualizacao=False)


if __name__ == "__main__":
    aguardar_horario(HORA_TREINO, f"Treinamento Matinal ({' + '.join(ATIVOS)})")

    roteador = preparar_roteador_portfolio()

    if not mt5.initialize():
        print("❌ Falha ao inicializar o MetaTrader 5 no treino.")
        exit()

    ok_treino = roteador.treinar_carteira(
        data_corte_mt5=None,
        num_velas_m5=NUM_VELAS_TREINO,
        min_velas=MIN_VELAS_TREINO,
        seed=42,
        verbose_treino=1,
    )
    mt5.shutdown()

    if not ok_treino or not roteador.modelos:
        print("❌ Falha ao treinar os modelos do portfólio. Encerrando.")
        exit()

    pisos_str = " | ".join(
        f"{s}:{cfg.get('limiar_compra', LIMIAR_COMPRA_BASE)*100:.1f}%"
        for s, cfg in ATIVOS_CARTEIRA.items()
        if s in roteador.modelos
    )
    print(f"🚀 MODELOS PRONTOS! Ativos treinados: [{pisos_str}] | Aguardando abertura ({HORA_INICIO_OPS.strftime('%H:%M:%S')} BRT)...")
    aguardar_horario(HORA_INICIO_OPS, "Início das Operações")

    roteador.resetar_dia()
    sincronizar_noticias_portfolio(roteador)

    estado = {
        simbolo: {
            "ultima_vela": None,
            "proxima_liberada_brt": None,
            "ops_hoje": 0,
        }
        for simbolo in roteador.modelos.keys()
    }

    banca_atual, loss_acumulado_dia, operacoes_pendentes, recuperou_sessao = restaurar_estado_do_dia(roteador, estado)
    nome_arquivo_live = os.path.basename(roteador.repo_telemetria.caminho_live)

    print(f"🎯 INICIANDO SESSÃO AO VIVO ({HORA_INICIO_OPS.strftime('%H:%M')} às {HORA_FIM_OPS.strftime('%H:%M')} BRT) — EXPIRAÇÃO {MINUTOS_EXPIRACAO} MIN")
    if recuperou_sessao:
        print(
            f"♻️ CRASH RECOVERY ATIVO: Sessão de hoje restaurada | Banca: ${banca_atual:.2f} | "
            f"Loss Dia: ${loss_acumulado_dia:.2f}/${LOSS_MAXIMO_DIA_USD:.2f} | "
            f"Placar: {roteador.wins_dia}W/{roteador.losses_dia}L | Pendentes: {len(operacoes_pendentes)} | "
            f"Quarentena: {sorted(list(roteador.ativos_quarentena_dia))}"
        )
    else:
        print(f"💰 Banca Única: ${BANCA_INICIAL:.2f} | Mão Fixa: ${VALOR_ENTRADA_FIXO_USD:.2f} | Loss Máx/Dia: ${LOSS_MAXIMO_DIA_USD:.2f}")
    print(f"🛡️ Pisos: {pisos_str} | Moderado +{BONUS_PISO_REGIME_MODERADO_PCT:.1f}% | Teto: {CONFIANCA_MAX_TETO:.1f}% | Spread Guard: {'ATIVO' if ATIVAR_SPREAD_GUARD else 'OFF'}")
    print(f"👻 Telemetria Live Isolada: '{nome_arquivo_live}' (Sombras: {'ATIVAS' if GRAVAR_SINAIS_SOMBRA else 'OFF'})\n")

    if SALVAR_JSON_ESTADO:
        salvar_estado_json(estado, "EM_ANDAMENTO", roteador, banca_atual, loss_acumulado_dia, operacoes_pendentes)

    ultimo_sync_noticias = time.monotonic()

    while True:
        agora_dt = datetime.datetime.now()
        agora_local = agora_dt.time()

        operacoes_pendentes, banca_atual, loss_acumulado_dia, houve_liq = processar_expiracoes_pendentes(
            operacoes_pendentes, agora_dt, roteador, estado, banca_atual, loss_acumulado_dia
        )
        if houve_liq and SALVAR_JSON_ESTADO:
            salvar_estado_json(estado, "EM_ANDAMENTO", roteador, banca_atual, loss_acumulado_dia, operacoes_pendentes)

        tem_trade_real_aberto = any(op["status_execucao"] == "EXECUTADO" for op in operacoes_pendentes)

        if agora_local > HORA_FIM_OPS and not operacoes_pendentes:
            print(f"\n🛑 Horário limite de Brasília ({HORA_FIM_OPS.strftime('%H:%M:%S')}) atingido e todas as expirações encerradas.")
            break

        if loss_acumulado_dia >= LOSS_MAXIMO_DIA_USD and not operacoes_pendentes:
            print(f"\n🛑 Limite diário de perda atingido (${loss_acumulado_dia:.2f} / ${LOSS_MAXIMO_DIA_USD:.2f}). Encerrando sessão.")
            break

        if roteador.atingiu_limite_diario() and not operacoes_pendentes:
            print(f"\n🏆 Limite operacional diário atingido ({roteador.ops_dia} ops | {roteador.losses_dia} losses). Encerrando.")
            break

        if ATIVAR_NOTICIAS and (time.monotonic() - ultimo_sync_noticias) >= INTERVALO_SYNC_NOTICIAS_SEG:
            sincronizar_noticias_portfolio(roteador)
            ultimo_sync_noticias = time.monotonic()

        if not mt5.initialize():
            time.sleep(5)
            continue

        velas_fechadas = {}
        for simbolo in estado.keys():
            rates = mt5.copy_rates_from_pos(simbolo, mt5.TIMEFRAME_M5, 1, 1)
            if rates is not None and len(rates) > 0:
                velas_fechadas[simbolo] = rates[0]

        simbolos_novos = []
        for simbolo, vela_atual in velas_fechadas.items():
            st = estado[simbolo]
            timestamp_vela = int(vela_atual['time'])
            if st["ultima_vela"] is not None and timestamp_vela <= st["ultima_vela"]:
                continue
            simbolos_novos.append(simbolo)

        pode_abrir_novas = (
            agora_local >= HORA_INICIO_OPS
            and agora_local <= HORA_FIM_OPS
            and loss_acumulado_dia < LOSS_MAXIMO_DIA_USD
            and not roteador.atingiu_limite_diario()
        )

        if not simbolos_novos or not pode_abrir_novas:
            if not pode_abrir_novas:
                for simbolo in simbolos_novos:
                    estado[simbolo]["ultima_vela"] = int(velas_fechadas[simbolo]['time'])
            mt5.shutdown()
            time.sleep(3)
            continue

        # Aguarda brevemente para todos os pares receberem o primeiro tick da nova vela M5
        if ATRASO_SYNC_VELA_SEG > 0:
            time.sleep(ATRASO_SYNC_VELA_SEG)
            for simbolo in estado.keys():
                rates = mt5.copy_rates_from_pos(simbolo, mt5.TIMEFRAME_M5, 1, 1)
                if rates is not None and len(rates) > 0:
                    velas_fechadas[simbolo] = rates[0]
            simbolos_novos = [
                s for s, v in velas_fechadas.items()
                if estado[s]["ultima_vela"] is None or int(v['time']) > estado[s]["ultima_vela"]
            ]

        t_decisao_inicio = time.perf_counter()
        candidatos, mapa_regimes, motivos_vela, simbolos_processados = montar_candidatos_portfolio(
            roteador, simbolos_novos, velas_fechadas, estado, agora_dt
        )
        escolhido = roteador.selecionar_melhor_entrada(candidatos, agora_dt)
        if escolhido is None:
            diagnosticar_candidatos_portfolio(roteador, candidatos, agora_dt, motivos_vela)
        tempo_execucao_ms = round((time.perf_counter() - t_decisao_inicio) * 1000.0, 2)

        mt5.shutdown()

        operou_vela = False

        if escolhido is not None:
            simbolo_op = escolhido["simbolo"]
            direcao_curta = "COMPRAR" if "COMPRA" in str(escolhido["direcao"]).upper() or "ALTA" in str(escolhido["direcao"]).upper() else "VENDER"
            confianca = float(escolhido["confianca"])
            prob_bruta = escolhido.get("prob_bruta")
            preco_in = float(escolhido["preco_entrada"])
            regime_op, cota_op, conv_min_op, info_op = mapa_regimes[simbolo_op]
            spread_pontos_op = info_op.get("spread_pontos")

            piso_efetivo = (
                conv_min_op
                + (roteador.losses_dia * ESCALONAMENTO_LOSS_DIA)
                + roteador.acrescimo_conviccao_9h(agora_dt)
                + roteador.acrescimo_conviccao_falsas_entradas(agora_dt)
            )
            dist_op = info_op.get("dist_sma21", 0.0)
            filtro_direcao_ok = not (
                regime_op == "DIRECAO"
                and ((direcao_curta == "COMPRAR" and dist_op < -0.00025) or (direcao_curta == "VENDER" and dist_op > 0.00025))
            )

            if piso_efetivo <= confianca <= CONFIANCA_MAX_TETO and filtro_direcao_ok:
                ts_base = int(velas_fechadas[simbolo_op]['time'])
                dt_abertura_base_mt5 = datetime.datetime.fromtimestamp(ts_base)
                dt_fechamento_base_mt5 = dt_abertura_base_mt5 + datetime.timedelta(minutes=5)
                dt_expiracao_mt5 = dt_fechamento_base_mt5 + datetime.timedelta(minutes=MINUTOS_EXPIRACAO)
                dt_vela_prevista_mt5 = dt_expiracao_mt5 - datetime.timedelta(minutes=5)
                dt_exp_brt = agora_dt + datetime.timedelta(minutes=MINUTOS_EXPIRACAO)
                direcao_label = "ALTA (COMPRAR) 🟢" if direcao_curta == "COMPRAR" else "BAIXA (VENDER) 🔴"

                if not tem_trade_real_aberto:
                    operou_vela = True
                    restante_loss_usd = max(0.0, LOSS_MAXIMO_DIA_USD - loss_acumulado_dia)
                    valor_trade = min(VALOR_ENTRADA_FIXO_USD, restante_loss_usd if restante_loss_usd > 0 else VALOR_ENTRADA_FIXO_USD)
                    estado[simbolo_op]["ops_hoje"] += 1

                    salvar_palpite_csv(
                        "PORTFOLIO_UNICO",
                        simbolo_op,
                        agora_dt,
                        dt_abertura_base_mt5,
                        dt_vela_prevista_mt5,
                        dt_expiracao_mt5,
                        preco_in,
                        direcao_label,
                        confianca,
                        regime_op,
                        spread_pontos=spread_pontos_op,
                        status_execucao="EXECUTADO",
                    )

                    operacoes_pendentes.append({
                        "status_execucao": "EXECUTADO",
                        "simbolo": simbolo_op,
                        "direcao_curta": direcao_curta,
                        "confianca": confianca,
                        "prob_bruta": prob_bruta,
                        "piso_efetivo": piso_efetivo,
                        "regime_op": regime_op,
                        "info_op": info_op,
                        "preco_in": preco_in,
                        "spread_pontos": spread_pontos_op,
                        "tempo_execucao_ms": tempo_execucao_ms,
                        "valor_trade": valor_trade,
                        "dt_abertura_brt": agora_dt,
                        "dt_exp_brt": dt_exp_brt,
                    })

                    spread_txt = f"{spread_pontos_op} pts" if spread_pontos_op is not None else "N/A"
                    print("=" * 65)
                    print(f"📌 [PORTFOLIO_UNICO | {simbolo_op}] PALPITE REGISTRADO [{regime_op} | cota={cota_op}]")
                    print(f"🕒 HORÁRIO BRASÍLIA    : {agora_dt.strftime('%H:%M:%S')} -> Expira {dt_exp_brt.strftime('%H:%M:%S')} BRT")
                    print(f"📊 CONFIANÇA / PISO    : {confianca:.2f}% / {piso_efetivo:.1f}% | Mão Fixa: ${valor_trade:.2f}")
                    print(f"📡 EXECUÇÃO / SPREAD   : Spread {spread_txt} | Latência Decisão: {tempo_execucao_ms:.1f} ms")
                    print(f"🎯 SINAL DE OPERAÇÃO   : {direcao_label}")
                    print("🔄 Loop M5 segue monitorando sinais sombra até a expiração...")
                    print("=" * 65 + "\n")

                    if SALVAR_JSON_ESTADO:
                        salvar_estado_json(estado, "EM_ANDAMENTO", roteador, banca_atual, loss_acumulado_dia, operacoes_pendentes)

                elif GRAVAR_SINAIS_SOMBRA:
                    ja_tem_sombra_ativo = any(
                        op["status_execucao"] == "SOMBRA_OCUPADO" and op["simbolo"] == simbolo_op
                        for op in operacoes_pendentes
                    )
                    if not ja_tem_sombra_ativo:
                        operou_vela = True
                        salvar_palpite_csv(
                            "PORTFOLIO_UNICO",
                            simbolo_op,
                            agora_dt,
                            dt_abertura_base_mt5,
                            dt_vela_prevista_mt5,
                            dt_expiracao_mt5,
                            preco_in,
                            direcao_label,
                            confianca,
                            regime_op,
                            spread_pontos=spread_pontos_op,
                            status_execucao="SOMBRA_OCUPADO",
                        )
                        operacoes_pendentes.append({
                            "status_execucao": "SOMBRA_OCUPADO",
                            "simbolo": simbolo_op,
                            "direcao_curta": direcao_curta,
                            "confianca": confianca,
                            "prob_bruta": prob_bruta,
                            "piso_efetivo": piso_efetivo,
                            "regime_op": regime_op,
                            "info_op": info_op,
                            "preco_in": preco_in,
                            "spread_pontos": spread_pontos_op,
                            "tempo_execucao_ms": tempo_execucao_ms,
                            "valor_trade": 0.0,
                            "dt_abertura_brt": agora_dt,
                            "dt_exp_brt": dt_exp_brt,
                        })
                        print(f"👻 [SOMBRA | {simbolo_op}] Sinal capturado durante trade ativo: {direcao_curta} ({confianca:.1f}%/{piso_efetivo:.1f}%) -> Expira {dt_exp_brt.strftime('%H:%M:%S')} BRT")
            else:
                motivos_vela[simbolo_op] = f"Piso/Teto({direcao_curta[0]}:{confianca:.1f}%/{piso_efetivo:.1f}%)"

        if not operou_vela and simbolos_processados:
            tag_ocupado = " [TradeAtivo]" if tem_trade_real_aberto else ""
            resumo_motivos = " | ".join(
                f"{s}: {motivos_vela.get(s, 'SemSinal')}" for s in simbolos_processados
            )
            print(f"⏳ [BRT {agora_dt.strftime('%H:%M:%S')}]{tag_ocupado} Sem entrada -> {resumo_motivos}")

        time.sleep(3)

    if SALVAR_JSON_ESTADO:
        salvar_estado_json(estado, "FINALIZADA", roteador, banca_atual, loss_acumulado_dia, operacoes_pendentes)

    print(
        f"\n🎉 SESSÃO AO VIVO FINALIZADA — Banca: ${banca_atual:.2f} | "
        f"Loss Dia: ${loss_acumulado_dia:.2f}/${LOSS_MAXIMO_DIA_USD:.2f} | "
        f"Placar: {roteador.wins_dia}W/{roteador.losses_dia}L!"
    )