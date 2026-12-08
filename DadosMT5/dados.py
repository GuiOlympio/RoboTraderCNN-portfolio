import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

import json
import datetime
import MetaTrader5 as mt5
import pandas as pd
import numpy as np
from sklearn.preprocessing import RobustScaler


class DadosMT5:
    """
    Extrai dados do MetaTrader 5 em M1, M5 e M10, calcula indicadores técnicos
    e features estacionárias de Price Action, microestrutura, absorção Wyckoff,
    custo de liquidez (spread/ATR), níveis institucionais (PDH/PDL/DailyOpen/Ásia)
    e ciclo horário/semanal, normaliza cada timeframe em sua própria escala e
    alinha cronologicamente pelo horário de fechamento. Suporta também a Camada 2 (Contexto Macro).
    """
    def __init__(self, simbolo="EURUSD", tamanho_janela=30, horizonte_velas=6, zona_morta_atr=0.35):
        self.simbolo = simbolo
        self.tamanho_janela = tamanho_janela
        self.horizonte_velas = horizonte_velas
        self.zona_morta_atr = zona_morta_atr

        self.scaler_m5 = RobustScaler()
        self.scaler_m1 = RobustScaler()
        self.scaler_m10 = RobustScaler()
        self.scaler_inst_m5 = RobustScaler()
        self.scalers_macro = {}
        self.ativos_macro_ativos = []
        self.coletor_ancora = None

        self.features = ['open', 'high', 'low', 'close', 'tick_volume', 'dist_sma21', 'rsi', 'atr', 'retorno']

        # Features 100% estacionárias replicadas nos 3 timeframes (M5, M1, M10)
        self.features_estacionarias = [
            'corpo_rel', 'pavio_sup_rel', 'pavio_inf_rel', 'amplitude_rel',
            'clv', 'pressao_pavios', 'vol_rel20', 'esforco_vs_resultado',
            'spread_rel20', 'spread_norm',
            'dist_sma21', 'rsi', 'atr_rel', 'retorno'
        ]

        # Features institucionais exclusivas do M5 (níveis de liquidez de sessão/dia anterior)
        self.features_institucionais_m5 = [
            'dist_pdh', 'dist_pdl', 'dist_daily_open', 'dist_asia_high', 'dist_asia_low'
        ]

        self.features_macro_base = ['retorno', 'dist_sma21', 'rsi', 'atr_rel']

    def salvar_serie_csv(self, df, caminho_csv):
        """Salva série tabular de velas/indicadores em CSV (formato ideal para volume/análise)."""
        if df is None or df.empty:
            return False
        df.to_csv(caminho_csv, index=False)
        return True

    def carregar_serie_csv(self, caminho_csv):
        """Carrega série tabular em CSV caso exista."""
        if not os.path.exists(caminho_csv):
            return None
        return pd.read_csv(caminho_csv)

    def salvar_snapshot_json(self, caminho_json, info_extra=None):
        """Salva metadados/estado leve da configuração e ativos macro em JSON."""
        payload = {
            "simbolo": self.simbolo,
            "tamanho_janela": self.tamanho_janela,
            "horizonte_velas": self.horizonte_velas,
            "zona_morta_atr": self.zona_morta_atr,
            "ativos_macro_ativos": list(self.ativos_macro_ativos),
            "features_estacionarias": list(self.features_estacionarias),
            "features_institucionais_m5": list(self.features_institucionais_m5),
            "atualizado_em": datetime.datetime.now().isoformat(),
        }
        if isinstance(info_extra, dict):
            payload.update(info_extra)

        with open(caminho_json, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, ensure_ascii=False)
        return True

    def carregar_snapshot_json(self, caminho_json):
        """Carrega snapshot JSON se existir."""
        if not os.path.exists(caminho_json):
            return None
        try:
            with open(caminho_json, "r", encoding="utf-8") as f:
                return json.load(f)
        except (json.JSONDecodeError, OSError):
            return None

    def conectar_mt5(self):
        if not mt5.initialize():
            print(f"❌ Falha ao conectar ao MT5. Código de erro: {mt5.last_error()}")
            return False
        return True

    def desconectar_mt5(self):
        mt5.shutdown()

    def _ponto_simbolo(self):
        return 0.01 if "JPY" in str(self.simbolo).upper() else 0.0001

    def _calcular_niveis_institucionais(self, df):
        """
        Calcula distâncias normalizadas pelo ATR até níveis institucionais de liquidez
        sem data leakage:
        - PDH / PDL: Máxima e Mínima do pregão anterior completo
        - Daily Open: Abertura do pregão atual
        - Asia High / Asia Low: Máxima e Mínima da sessão asiática (00:00 às 09:00 servidor MT5)
        """
        eps = 1e-10
        dt_srv = pd.to_datetime(df['time'], unit='s')
        data_dia = dt_srv.dt.date
        hora_srv = dt_srv.dt.hour

        # Estatísticas por pregão para obter PDH e PDL do dia anterior
        agg_dia = df.groupby(data_dia).agg(
            high_dia=('high', 'max'),
            low_dia=('low', 'min'),
            open_dia=('open', 'first'),
        )
        agg_dia['pdh'] = agg_dia['high_dia'].shift(1).bfill()
        agg_dia['pdl'] = agg_dia['low_dia'].shift(1).bfill()

        mapa_pdh = agg_dia['pdh'].to_dict()
        mapa_pdl = agg_dia['pdl'].to_dict()
        mapa_open = agg_dia['open_dia'].to_dict()

        pdh_serie = pd.Series(data_dia).map(mapa_pdh).values
        pdl_serie = pd.Series(data_dia).map(mapa_pdl).values
        daily_open_serie = pd.Series(data_dia).map(mapa_open).values

        # Sessão Asiática (00:00 até 08:59 no relógio do servidor MT5 = 19:00 até 03:59 BRT)
        # Usa máximo/mínimo acumulado até o momento para nunca olhar velas futuras da sessão
        em_asia = hora_srv < 9
        high_asia_cand = np.where(em_asia, df['high'].values, np.nan)
        low_asia_cand = np.where(em_asia, df['low'].values, np.nan)

        asia_high_serie = (
            pd.Series(high_asia_cand)
            .groupby(data_dia)
            .cummax()
            .groupby(data_dia)
            .ffill()
            .bfill()
            .values
        )
        asia_low_serie = (
            pd.Series(low_asia_cand)
            .groupby(data_dia)
            .cummin()
            .groupby(data_dia)
            .ffill()
            .bfill()
            .values
        )

        atr_safe = df['atr'].values + eps
        close_vals = df['close'].values

        df['dist_pdh'] = (close_vals - pdh_serie) / atr_safe
        df['dist_pdl'] = (close_vals - pdl_serie) / atr_safe
        df['dist_daily_open'] = (close_vals - daily_open_serie) / atr_safe
        df['dist_asia_high'] = (close_vals - asia_high_serie) / atr_safe
        df['dist_asia_low'] = (close_vals - asia_low_serie) / atr_safe
        return df

    def _adicionar_indicadores(self, df):
        df = df.copy()
        eps = 1e-10

        df['corpo_rel'] = (df['close'] - df['open']) / (df['open'] + eps)
        topo_corpo = np.maximum(df['open'], df['close'])
        fundo_corpo = np.minimum(df['open'], df['close'])
        pavio_sup = (df['high'] - topo_corpo).clip(lower=0.0)
        pavio_inf = (fundo_corpo - df['low']).clip(lower=0.0)
        amplitude = (df['high'] - df['low']).clip(lower=0.0)
        corpo_abs = (df['close'] - df['open']).abs()

        df['pavio_sup_rel'] = pavio_sup / (df['open'] + eps)
        df['pavio_inf_rel'] = pavio_inf / (df['open'] + eps)
        df['amplitude_rel'] = amplitude / (df['open'] + eps)

        # Microestrutura / fluxo estacionário
        df['clv'] = ((df['close'] - df['low']) - (df['high'] - df['close'])) / (amplitude + eps)
        df['pressao_pavios'] = (pavio_inf - pavio_sup) / (amplitude + eps)

        high_low = df['high'] - df['low']
        high_close = np.abs(df['high'] - df['close'].shift())
        low_close = np.abs(df['low'] - df['close'].shift())
        tr = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
        df['atr'] = tr.rolling(window=14).mean()
        df['atr_rel'] = df['atr'] / (df['close'] + eps)

        if 'tick_volume' in df.columns:
            vol = df['tick_volume'].astype(float)
            vol_ma20 = vol.rolling(window=20).mean()
            df['vol_rel20'] = vol / (vol_ma20 + eps)
            # Índice de Absorção de Wyckoff (esforço de ticks vs deslocamento normalizado pelo ATR)
            vol_norm = vol / (vol_ma20 + eps)
            desloc_norm = (corpo_abs / (df['atr'] + eps)) + 0.10
            df['esforco_vs_resultado'] = vol_norm / desloc_norm
        else:
            df['vol_rel20'] = 1.0
            df['esforco_vs_resultado'] = 1.0

        if 'spread' in df.columns:
            spr = df['spread'].astype(float)
            df['spread_rel20'] = spr / (spr.rolling(window=20).mean() + eps)
            ponto = self._ponto_simbolo()
            df['spread_norm'] = (spr * ponto) / (df['atr'] + eps)
        else:
            df['spread_rel20'] = 1.0
            df['spread_norm'] = 0.0

        sma_21 = df['close'].rolling(window=21).mean()
        df['dist_sma21'] = (df['close'] - sma_21) / (sma_21 + eps)

        delta = df['close'].diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
        rs = gain / (loss + eps)
        df['rsi'] = 100 - (100 / (1 + rs))

        df['retorno'] = df['close'].pct_change()

        # Codificação cíclica de horário intradiário e dia da semana (0=Seg .. 4=Sex)
        if 'time' in df.columns:
            segundos_dia = df['time'].astype(np.int64) % 86400
            angulo_hora = 2.0 * np.pi * (segundos_dia / 86400.0)
            df['hora_sin'] = np.sin(angulo_hora)
            df['hora_cos'] = np.cos(angulo_hora)

            dia_semana = pd.to_datetime(df['time'], unit='s').dt.weekday.clip(upper=4).values
            angulo_sem = 2.0 * np.pi * (dia_semana / 5.0)
            df['dia_sem_sin'] = np.sin(angulo_sem)
            df['dia_sem_cos'] = np.cos(angulo_sem)
        else:
            df['hora_sin'] = 0.0
            df['hora_cos'] = 1.0
            df['dia_sem_sin'] = 0.0
            df['dia_sem_cos'] = 1.0

        # Níveis institucionais de liquidez (PDH, PDL, Daily Open, Sessão Asiática)
        df = self._calcular_niveis_institucionais(df)

        df = df.dropna().reset_index(drop=True)
        return df

    def _rotular_alvo_limpo(self, df_m5):
        """
        Gera rótulo direcional (1 = ALTA, 0 = BAIXA) e marca como -1 (ruído)
        velas cujo deslocamento futuro em `horizonte_velas` foi menor que
        `zona_morta_atr * ATR`, evitando que a CNN aprenda ruído lateral.
        """
        df = df_m5.copy()
        delta_futuro = df['close'].shift(-self.horizonte_velas) - df['close']
        limiar_ruido = df['atr'] * float(self.zona_morta_atr)

        alvo = np.where(
            delta_futuro > limiar_ruido,
            1,
            np.where(delta_futuro < -limiar_ruido, 0, -1)
        )
        df['target'] = alvo
        return df.iloc[:-self.horizonte_velas].reset_index(drop=True)

    def _alinhar_timeframes(self, df_m5, df_m1, df_m10, treinar_scalers=False, cols_usar=None, fracao_treino_scaler=0.80):
        # FASE 2 (Ginga, 2026-12-05): o scaler NAO pode ser ajustado com o
        # historico inteiro. A validacao e os ultimos 20% (ver ModeloCNN.treinar),
        # entao o scaler e ajustado so com os primeiros 80% cronologicos e
        # aplicado (transform) em tudo. Antes era fit_transform em 100%.
        cols = cols_usar if cols_usar is not None else self.features
        cols_inst = self.features_institucionais_m5

        if treinar_scalers:
            def _ajustar_transformar(scaler, valores):
                corte = max(1, int(len(valores) * fracao_treino_scaler))
                scaler.fit(valores[:corte])
                return np.clip(scaler.transform(valores), -5.0, 5.0)

            mat_m5 = _ajustar_transformar(self.scaler_m5, df_m5[cols].values)
            mat_m1 = _ajustar_transformar(self.scaler_m1, df_m1[cols].values)
            mat_m10 = _ajustar_transformar(self.scaler_m10, df_m10[cols].values)
            mat_inst = _ajustar_transformar(self.scaler_inst_m5, df_m5[cols_inst].values)
        else:
            mat_m5 = np.clip(self.scaler_m5.transform(df_m5[cols].values), -5.0, 5.0)
            mat_m1 = np.clip(self.scaler_m1.transform(df_m1[cols].values), -5.0, 5.0)
            mat_m10 = np.clip(self.scaler_m10.transform(df_m10[cols].values), -5.0, 5.0)
            mat_inst = np.clip(self.scaler_inst_m5.transform(df_m5[cols_inst].values), -5.0, 5.0)

        norm_m5 = pd.DataFrame(mat_m5, columns=[f"{c}_m5" for c in cols])
        for idx_c, c_inst in enumerate(cols_inst):
            norm_m5[f"{c_inst}_m5"] = mat_inst[:, idx_c]

        # Colunas cíclicas já vêm naturalmente em [-1, 1]
        norm_m5['hora_sin_m5'] = df_m5['hora_sin'].values
        norm_m5['hora_cos_m5'] = df_m5['hora_cos'].values
        norm_m5['dia_sem_sin_m5'] = df_m5['dia_sem_sin'].values
        norm_m5['dia_sem_cos_m5'] = df_m5['dia_sem_cos'].values
        norm_m5['time'] = df_m5['time'].values + 300
        if 'target' in df_m5.columns:
            norm_m5['target'] = df_m5['target'].values

        norm_m1 = pd.DataFrame(mat_m1, columns=[f"{c}_m1" for c in cols])
        norm_m1['time'] = df_m1['time'].values + 60

        norm_m10 = pd.DataFrame(mat_m10, columns=[f"{c}_m10" for c in cols])
        norm_m10['time'] = df_m10['time'].values + 600

        norm_m5 = norm_m5.sort_values('time').reset_index(drop=True)
        norm_m1 = norm_m1.sort_values('time').reset_index(drop=True)
        norm_m10 = norm_m10.sort_values('time').reset_index(drop=True)

        df_fundido = pd.merge_asof(norm_m5, norm_m1, on='time', direction='backward')
        df_fundido = pd.merge_asof(df_fundido, norm_m10, on='time', direction='backward')

        return df_fundido.dropna().reset_index(drop=True)

    def _preparar_bloco_macro(self, df_rates_macro, ativo_macro, treinar_scaler=False):
        df_ind = self._adicionar_indicadores(df_rates_macro)
        if df_ind.empty:
            return None

        if treinar_scaler:
            # FASE 2: mesmo principio do _alinhar_timeframes — ajustar o scaler
            # so com os primeiros 80% cronologicos, nunca com o historico inteiro.
            scaler = RobustScaler()
            valores_macro = df_ind[self.features_macro_base].values
            corte_macro = max(1, int(len(valores_macro) * 0.80))
            scaler.fit(valores_macro[:corte_macro])
            mat = np.clip(scaler.transform(valores_macro), -5.0, 5.0)
            self.scalers_macro[ativo_macro] = scaler
        else:
            scaler = self.scalers_macro.get(ativo_macro)
            if scaler is None:
                return None
            mat = np.clip(scaler.transform(df_ind[self.features_macro_base].values), -5.0, 5.0)

        df_norm = pd.DataFrame(mat, columns=[f"{c}_{ativo_macro}" for c in self.features_macro_base])
        df_norm['time'] = df_ind['time'].values + 300
        return df_norm.sort_values('time').reset_index(drop=True)

    def _construir_janelas(self, matriz_valores, targets=None):
        X = []
        y = [] if targets is not None else None
        for i in range(self.tamanho_janela - 1, len(matriz_valores)):
            if targets is not None and targets[i] < 0:
                continue
            X.append(matriz_valores[i - self.tamanho_janela + 1 : i + 1])
            if targets is not None:
                y.append(targets[i])
        X_arr = np.array(X, dtype=np.float32)
        if targets is not None:
            return X_arr, np.array(y, dtype=np.float32)
        return X_arr

    def obter_historico_multitimeframe(self, num_velas_m5=25000, data_corte=None, usar_estacionarias=False):
        if not self.conectar_mt5():
            return None, None

        cols_escolhidas = self.features_estacionarias if usar_estacionarias else self.features
        total_cols = len(cols_escolhidas) * 3 + len(self.features_institucionais_m5) + 4
        modo_txt = f"Estacionário v2 ({total_cols} cols)" if usar_estacionarias else f"MTF Dinâmico ({total_cols} cols)"
        print(f"🔄 Conectando ao MT5 e baixando histórico {modo_txt} [Horizonte={self.horizonte_velas} velas] para {self.simbolo}...")

        if data_corte is None:
            rates_m5 = mt5.copy_rates_from_pos(self.simbolo, mt5.TIMEFRAME_M5, 1, num_velas_m5)
            rates_m1 = mt5.copy_rates_from_pos(self.simbolo, mt5.TIMEFRAME_M1, 1, num_velas_m5 * 5)
            rates_m10 = mt5.copy_rates_from_pos(self.simbolo, mt5.TIMEFRAME_M10, 1, int(num_velas_m5 / 2) + 100)
        else:
            corte_seguro = data_corte - datetime.timedelta(seconds=1)
            rates_m5 = mt5.copy_rates_from(self.simbolo, mt5.TIMEFRAME_M5, corte_seguro, num_velas_m5)
            rates_m1 = mt5.copy_rates_from(self.simbolo, mt5.TIMEFRAME_M1, corte_seguro, num_velas_m5 * 5)
            rates_m10 = mt5.copy_rates_from(self.simbolo, mt5.TIMEFRAME_M10, corte_seguro, int(num_velas_m5 / 2) + 100)

        self.desconectar_mt5()

        if rates_m5 is None or rates_m1 is None or rates_m10 is None:
            print(f"❌ Falha ao obter velas de {self.simbolo} no MT5.")
            return None, None

        df_m5 = self._adicionar_indicadores(pd.DataFrame(rates_m5))
        df_m1 = self._adicionar_indicadores(pd.DataFrame(rates_m1))
        df_m10 = self._adicionar_indicadores(pd.DataFrame(rates_m10))

        if df_m5.empty or df_m1.empty or df_m10.empty:
            print(f"⚠️ Cache insuficiente de velas para {self.simbolo} nessa data.")
            return None, None

        df_m5 = self._rotular_alvo_limpo(df_m5)

        df_fundido = self._alinhar_timeframes(df_m5, df_m1, df_m10, treinar_scalers=True, cols_usar=cols_escolhidas)

        if len(df_fundido) < self.tamanho_janela:
            return None, None

        colunas_features = [col for col in df_fundido.columns if col not in ['time', 'target']]
        matriz_valores = df_fundido[colunas_features].values
        targets = df_fundido['target'].values

        X, y = self._construir_janelas(matriz_valores, targets)
        print(f"📊 [{self.simbolo}] Processado (sem ruído): X={X.shape}, y={y.shape}\n")
        return X, y

    def obter_ultima_janela_multitimeframe(self, usar_estacionarias=False):
        if not self.conectar_mt5():
            return None

        cols_escolhidas = self.features_estacionarias if usar_estacionarias else self.features

        # 350 velas M5 (~29h) para garantir o dia anterior completo (PDH/PDL) + sessão asiática atual
        rates_m5 = mt5.copy_rates_from_pos(self.simbolo, mt5.TIMEFRAME_M5, 1, 350)
        rates_m1 = mt5.copy_rates_from_pos(self.simbolo, mt5.TIMEFRAME_M1, 1, 500)
        rates_m10 = mt5.copy_rates_from_pos(self.simbolo, mt5.TIMEFRAME_M10, 1, 180)
        self.desconectar_mt5()

        if rates_m5 is None or rates_m1 is None or rates_m10 is None:
            return None

        df_m5 = self._adicionar_indicadores(pd.DataFrame(rates_m5))
        df_m1 = self._adicionar_indicadores(pd.DataFrame(rates_m1))
        df_m10 = self._adicionar_indicadores(pd.DataFrame(rates_m10))

        if df_m5.empty or df_m1.empty or df_m10.empty:
            return None

        df_fundido = self._alinhar_timeframes(df_m5, df_m1, df_m10, treinar_scalers=False, cols_usar=cols_escolhidas)

        if len(df_fundido) < self.tamanho_janela:
            return None

        colunas_features = [col for col in df_fundido.columns if col != 'time']
        janela_atual = df_fundido[colunas_features].values[-self.tamanho_janela:]
        return np.expand_dims(janela_atual, axis=0).astype(np.float32)

    def obter_historico_contexto_macro(self, ativos_macro=("EURUSD", "EURJPY"), num_velas_m5=25000, data_corte=None):
        if not self.conectar_mt5():
            return None, None

        ativos_externos = [a for a in ativos_macro if a.upper() != self.simbolo.upper()]
        self.ativos_macro_ativos = []
        self.scalers_macro = {}

        if data_corte is None:
            rates_m5 = mt5.copy_rates_from_pos(self.simbolo, mt5.TIMEFRAME_M5, 1, num_velas_m5)
            rates_m1 = mt5.copy_rates_from_pos(self.simbolo, mt5.TIMEFRAME_M1, 1, num_velas_m5 * 5)
            rates_m10 = mt5.copy_rates_from_pos(self.simbolo, mt5.TIMEFRAME_M10, 1, int(num_velas_m5 / 2) + 100)
        else:
            corte_seguro = data_corte - datetime.timedelta(seconds=1)
            rates_m5 = mt5.copy_rates_from(self.simbolo, mt5.TIMEFRAME_M5, corte_seguro, num_velas_m5)
            rates_m1 = mt5.copy_rates_from(self.simbolo, mt5.TIMEFRAME_M1, corte_seguro, num_velas_m5 * 5)
            rates_m10 = mt5.copy_rates_from(self.simbolo, mt5.TIMEFRAME_M10, corte_seguro, int(num_velas_m5 / 2) + 100)

        rates_externos = {}
        for ativo in ativos_externos:
            mt5.symbol_select(ativo, True)
            if data_corte is None:
                r_ext = mt5.copy_rates_from_pos(ativo, mt5.TIMEFRAME_M5, 1, num_velas_m5 + 50)
            else:
                r_ext = mt5.copy_rates_from(ativo, mt5.TIMEFRAME_M5, corte_seguro, num_velas_m5 + 50)
            if r_ext is not None and len(r_ext) > 100:
                rates_externos[ativo] = r_ext
            else:
                print(f"⚠️ [Camada 2] Ativo macro '{ativo}' indisponível ou sem histórico suficiente no MT5. Ignorando.")

        self.desconectar_mt5()

        if rates_m5 is None or rates_m1 is None or rates_m10 is None:
            return None, None

        df_m5 = self._adicionar_indicadores(pd.DataFrame(rates_m5))
        df_m1 = self._adicionar_indicadores(pd.DataFrame(rates_m1))
        df_m10 = self._adicionar_indicadores(pd.DataFrame(rates_m10))

        if df_m5.empty or df_m1.empty or df_m10.empty:
            return None, None

        df_m5 = self._rotular_alvo_limpo(df_m5)

        df_fundido = self._alinhar_timeframes(
            df_m5, df_m1, df_m10, treinar_scalers=True, cols_usar=self.features_estacionarias
        )

        for ativo, r_ext in rates_externos.items():
            df_macro = self._preparar_bloco_macro(pd.DataFrame(r_ext), ativo, treinar_scaler=True)
            if df_macro is not None and not df_macro.empty:
                df_fundido = pd.merge_asof(df_fundido, df_macro, on='time', direction='backward')
                self.ativos_macro_ativos.append(ativo)

        df_fundido = df_fundido.dropna().reset_index(drop=True)
        if len(df_fundido) < self.tamanho_janela:
            return None, None

        colunas_features = [col for col in df_fundido.columns if col not in ['time', 'target']]
        matriz_valores = df_fundido[colunas_features].values
        targets = df_fundido['target'].values

        X, y = self._construir_janelas(matriz_valores, targets)
        print(f"🌐 [{self.simbolo}] Contexto Macro v2 ({'+'.join([self.simbolo] + self.ativos_macro_ativos)}): X={X.shape}, y={y.shape}\n")
        return X, y

    def obter_ultima_janela_contexto_macro(self, ativos_macro=None):
        ativos_alvo = list(ativos_macro) if ativos_macro is not None else list(self.ativos_macro_ativos)
        if not self.conectar_mt5():
            return None

        # 350 velas M5 (~29h) para garantir o pregão anterior completo (PDH/PDL) + sessão asiática
        rates_m5 = mt5.copy_rates_from_pos(self.simbolo, mt5.TIMEFRAME_M5, 1, 350)
        rates_m1 = mt5.copy_rates_from_pos(self.simbolo, mt5.TIMEFRAME_M1, 1, 500)
        rates_m10 = mt5.copy_rates_from_pos(self.simbolo, mt5.TIMEFRAME_M10, 1, 180)

        rates_externos = {}
        for ativo in ativos_alvo:
            mt5.symbol_select(ativo, True)
            r_ext = mt5.copy_rates_from_pos(ativo, mt5.TIMEFRAME_M5, 1, 120)
            if r_ext is not None:
                rates_externos[ativo] = r_ext

        self.desconectar_mt5()

        if rates_m5 is None or rates_m1 is None or rates_m10 is None:
            return None

        df_m5 = self._adicionar_indicadores(pd.DataFrame(rates_m5))
        df_m1 = self._adicionar_indicadores(pd.DataFrame(rates_m1))
        df_m10 = self._adicionar_indicadores(pd.DataFrame(rates_m10))

        if df_m5.empty or df_m1.empty or df_m10.empty:
            return None

        df_fundido = self._alinhar_timeframes(
            df_m5, df_m1, df_m10, treinar_scalers=False, cols_usar=self.features_estacionarias
        )

        for ativo in ativos_alvo:
            r_ext = rates_externos.get(ativo)
            if r_ext is None:
                return None
            df_macro = self._preparar_bloco_macro(pd.DataFrame(r_ext), ativo, treinar_scaler=False)
            if df_macro is None:
                return None
            df_fundido = pd.merge_asof(df_fundido, df_macro, on='time', direction='backward')

        df_fundido = df_fundido.dropna().reset_index(drop=True)
        if len(df_fundido) < self.tamanho_janela:
            return None

        colunas_features = [col for col in df_fundido.columns if col != 'time']
        janela_atual = df_fundido[colunas_features].values[-self.tamanho_janela:]
        return np.expand_dims(janela_atual, axis=0).astype(np.float32)

    def obter_historico_cross_estacionario(self, simbolo_ancora="EURUSD", num_velas_m5=25000, data_corte=None):
        print(f"🔗 Montando matriz Cross-Asset Estacionária ({self.simbolo} + {simbolo_ancora})...")
        X_princ, y_princ = self.obter_historico_multitimeframe(
            num_velas_m5=num_velas_m5, data_corte=data_corte, usar_estacionarias=True
        )

        self.coletor_ancora = DadosMT5(
            simbolo=simbolo_ancora,
            tamanho_janela=self.tamanho_janela,
            horizonte_velas=self.horizonte_velas,
            zona_morta_atr=self.zona_morta_atr
        )
        X_ancora, _ = self.coletor_ancora.obter_historico_multitimeframe(
            num_velas_m5=num_velas_m5, data_corte=data_corte, usar_estacionarias=True
        )

        if X_princ is None or X_ancora is None:
            return None, None

        min_amostras = min(len(X_princ), len(X_ancora))
        X_cross = np.concatenate((X_princ[-min_amostras:], X_ancora[-min_amostras:]), axis=2)
        y_final = y_princ[-min_amostras:]

        print(f"✅ Matriz Cross-Asset Estacionária pronta: {X_cross.shape} ({X_cross.shape[2]} features sem viés de preço)\n")
        return X_cross, y_final

    def obter_ultima_janela_cross_estacionaria(self):
        janela_princ = self.obter_ultima_janela_multitimeframe(usar_estacionarias=True)
        janela_ancora = self.coletor_ancora.obter_ultima_janela_multitimeframe(usar_estacionarias=True)

        if janela_princ is None or janela_ancora is None:
            return None

        return np.concatenate((janela_princ, janela_ancora), axis=2)