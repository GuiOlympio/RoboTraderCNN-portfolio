import datetime
import os
import pickle
import numpy as np
import pandas as pd
from dados import DadosMT5
from ModeloCNN import ModeloCNN, fixar_semente
from FiltroNoticias import FiltroNoticias
from RepositorioTelemetria import RepositorioTelemetria


class RoteadorPortfolio:
    CARTEIRA_PADRAO = {
        "AUDUSD": {
            "usar_macro": True,
            "ancoras": ("EURUSD", "USDJPY"),
            "limiar_compra": 0.680,
            "limiar_venda": 0.320,
        },
        "GBPUSD": {
            "usar_macro": True,
            "ancoras": ("EURUSD", "USDJPY"),
            "limiar_compra": 0.690,
            "limiar_venda": 0.310,
        },
        "USDJPY": {
            "usar_macro": True,
            "ancoras": ("EURUSD", "GBPUSD"),
            "limiar_compra": 0.715,
            "limiar_venda": 0.285,
        },
        "EURUSD": {
            "usar_macro": True,
            "ancoras": ("GBPUSD", "USDJPY"),
            "limiar_compra": 0.745,
            "limiar_venda": 0.255,
        },
    }

    def __init__(
        self,
        carteira=None,
        nome_grupo="PORTFOLIO_UNICO",
        limiar_compra=0.680,
        limiar_venda=0.320,
        confianca_max_teto=76.5,
        horas_bloqueadas=(13,),
        max_ops_dia=10,
        max_losses_dia=4,
        max_losses_seguidos_ativo=2,
        penalidade_loss_ativo=2.5,
        escalonamento_loss_dia=1.5,
        ativar_memoria_erros=False,
        limite_memoria_erros=150,
        peso_erro_treino=2.0,
        ativar_noticias=True,
        noticias_antes=30,
        noticias_depois=30,
        janela_pos_vies_min=45,
        bonus_vies_noticia_score=2.0,
        reducao_piso_vies_noticia=1.5,
        atr_ratio_max_pos_choque=1.45,
        bloquear_feriados=True,
        incluir_feriados_oficiais=True,
        caminho_cache_noticias=None,
        caminho_csv_noticias="historico_noticias.csv",
        fuso_padrao_sem_tz=None,
        urls_extras=None,
        caminhos_bases_extras=None,
        diretorio_snapshots=None,
        ativar_atr_guard=True,
        atr_periodo=14,
        atr_janela_media=100,
        atr_ratio_min=0.85,
        atr_ratio_max=1.95,
        tamanho_janela=30,
        horizonte_velas=6,
        ativar_filtro_falsas_entradas=True,
        min_falsas_para_cautela=2,
        bonus_conv_falsa_entrada=1.0,
        ativar_filtro_9h=True,
        bonus_conv_9h=1.0,
        modo_live=True,
    ):
        self.nome_grupo = str(nome_grupo)
        self.carteira = dict(carteira) if carteira is not None else dict(self.CARTEIRA_PADRAO)
        self.limiar_compra_base = float(limiar_compra)
        self.limiar_venda_base = float(limiar_venda)
        self.confianca_max_teto = float(confianca_max_teto)
        self.horas_bloqueadas = tuple(int(h) for h in horas_bloqueadas) if horas_bloqueadas else ()
        self.max_ops_dia = int(max_ops_dia)
        self.max_losses_dia = int(max_losses_dia)
        self.max_losses_seguidos_ativo = int(max_losses_seguidos_ativo)
        self.penalidade_loss_ativo = float(penalidade_loss_ativo)
        self.escalonamento_loss_dia = float(escalonamento_loss_dia)

        self.ativar_memoria_erros = bool(ativar_memoria_erros)
        self.limite_memoria_erros = int(limite_memoria_erros)
        self.peso_erro_treino = float(peso_erro_treino)
        self.memoria_erros = {s: {"X": [], "y": []} for s in self.carteira}

        self.historico_falsas_entradas = []
        self.ativar_filtro_falsas_entradas = bool(ativar_filtro_falsas_entradas)
        self.min_falsas_para_cautela = int(min_falsas_para_cautela)
        self.bonus_conv_falsa_entrada = float(bonus_conv_falsa_entrada)

        self.ativar_filtro_9h = bool(ativar_filtro_9h)
        self.bonus_conv_9h = float(bonus_conv_9h)

        self.ativar_noticias = bool(ativar_noticias)
        self.noticias_antes = int(noticias_antes)
        self.noticias_depois = int(noticias_depois)
        self.janela_pos_vies_min = int(janela_pos_vies_min)
        self.bonus_vies_noticia_score = float(bonus_vies_noticia_score)
        self.reducao_piso_vies_noticia = float(reducao_piso_vies_noticia)
        self.atr_ratio_max_pos_choque = float(atr_ratio_max_pos_choque)
        self.bloquear_feriados = bool(bloquear_feriados)
        self.incluir_feriados_oficiais = bool(incluir_feriados_oficiais)
        self.caminho_cache_noticias = caminho_cache_noticias
        self.caminho_csv_noticias = caminho_csv_noticias
        self.fuso_padrao_sem_tz = fuso_padrao_sem_tz
        self.urls_extras = list(urls_extras) if urls_extras else []
        self.caminhos_bases_extras = list(caminhos_bases_extras) if caminhos_bases_extras else []
        self.diretorio_snapshots = diretorio_snapshots
        self.modo_live = bool(modo_live)

        self.ativar_atr_guard = bool(ativar_atr_guard)
        self.atr_periodo = int(atr_periodo)
        self.atr_janela_media = int(atr_janela_media)
        self.atr_ratio_min = float(atr_ratio_min)
        self.atr_ratio_max = float(atr_ratio_max)

        self.tamanho_janela = int(tamanho_janela)
        self.horizonte_velas = int(horizonte_velas)

        self.modelos = {}
        self.coletores = {}
        self.filtros_noticias = {}
        self.filtro_noticias_global = None

        self.ops_dia = 0
        self.wins_dia = 0
        self.losses_dia = 0
        self.losses_seguidos_por_ativo = {simbolo: 0 for simbolo in self.carteira}
        self.ativos_quarentena_dia = set()
        self.bloq_noticias_dia = 0
        self.bloq_vies_noticias_dia = 0
        self.bloq_atr_dia = 0

        self._inicializar_filtros_noticias()
        self.repo_telemetria = RepositorioTelemetria()

    @staticmethod
    def _extrair_moedas(simbolo):
        limpo = "".join(c for c in str(simbolo).upper() if c.isalpha())
        return (limpo[:3], limpo[3:6]) if len(limpo) >= 6 else ("EUR", "USD")

    def _todas_moedas_carteira(self):
        moedas = set()
        for simbolo in self.carteira:
            m1, m2 = self._extrair_moedas(simbolo)
            moedas.add(m1)
            moedas.add(m2)
        return tuple(sorted(moedas))

    def _criar_instancia_filtro_noticias(self, moedas):
        impactos = ("high", "holiday") if self.bloquear_feriados else ("high",)
        kwargs = dict(
            moedas=moedas,
            minutos_antes=self.noticias_antes,
            minutos_depois=self.noticias_depois,
            caminho_cache=self.caminho_cache_noticias,
            caminho_fallback_local=self.caminho_csv_noticias,
            bloquear_feriados=self.bloquear_feriados,
            impactos_bloqueados=impactos,
            fuso_padrao_sem_tz=self.fuso_padrao_sem_tz,
            urls_extras=self.urls_extras,
            caminhos_bases_extras=self.caminhos_bases_extras,
            diretorio_snapshots=self.diretorio_snapshots,
            incluir_feriados_oficiais=self.incluir_feriados_oficiais,
        )
        try:
            fn = FiltroNoticias(janela_pos_vies_min=self.janela_pos_vies_min, **kwargs)
        except TypeError:
            fn = FiltroNoticias(**kwargs)

        if self.ativar_noticias:
            carregou = False
            if not self.modo_live and self.caminho_csv_noticias:
                carregou = bool(fn.carregar_historico(self.caminho_csv_noticias, substituir=True))
            if not carregou:
                fn.carregar_feed_ao_vivo()
        return fn

    def _inicializar_filtros_noticias(self):
        self.filtros_noticias.clear()
        self.filtro_noticias_global = self._criar_instancia_filtro_noticias(self._todas_moedas_carteira())
        for simbolo in self.carteira:
            moedas = self._extrair_moedas(simbolo)
            self.filtros_noticias[simbolo] = self._criar_instancia_filtro_noticias(moedas)

    def preparar_execucao_live(self, bloquear_feriados=None):
        self.modo_live = True
        if bloquear_feriados is not None:
            self.bloquear_feriados = bool(bloquear_feriados)

        todos_filtros = list(self.filtros_noticias.values())
        if self.filtro_noticias_global is not None:
            todos_filtros.append(self.filtro_noticias_global)

        for fn in todos_filtros:
            if hasattr(fn, "bloquear_feriados"):
                fn.bloquear_feriados = self.bloquear_feriados
            if hasattr(fn, "impactos_bloqueados") and isinstance(fn.impactos_bloqueados, set):
                if self.bloquear_feriados:
                    fn.impactos_bloqueados.add("holiday")
                else:
                    fn.impactos_bloqueados.discard("holiday")
            if self.ativar_noticias and hasattr(fn, "carregar_feed_ao_vivo"):
                fn.carregar_feed_ao_vivo(forcar_atualizacao=False)

    def atualizar_feed_noticias_ao_vivo(self, forcar_atualizacao=False):
        if not self.ativar_noticias:
            return
        todos_filtros = list(self.filtros_noticias.values())
        if self.filtro_noticias_global is not None:
            todos_filtros.append(self.filtro_noticias_global)

        for fn in todos_filtros:
            if hasattr(fn, "carregar_feed_ao_vivo"):
                try:
                    fn.carregar_feed_ao_vivo(forcar_atualizacao=forcar_atualizacao)
                except TypeError:
                    fn.carregar_feed_ao_vivo()

    def resetar_dia(self):
        self.ops_dia = 0
        self.wins_dia = 0
        self.losses_dia = 0
        self.losses_seguidos_por_ativo = {simbolo: 0 for simbolo in self.carteira}
        self.ativos_quarentena_dia = set()
        self.bloq_noticias_dia = 0
        self.bloq_vies_noticias_dia = 0
        self.bloq_atr_dia = 0
        if self.modo_live:
            self.historico_falsas_entradas.clear()

    def limpar_historico_falsas_entradas(self):
        self.historico_falsas_entradas.clear()

    def _falsas_no_dia(self, data_str):
        return [item for item in self.historico_falsas_entradas if item.get("data_pregao") == data_str]

    def _falsas_na_hora_no_dia(self, data_str, hora_cheia):
        return [
            item
            for item in self.historico_falsas_entradas
            if item.get("data_pregao") == data_str and item.get("hora_cheia") == hora_cheia
        ]

    def acrescimo_conviccao_9h(self, dt_brt=None):
        if not self.ativar_filtro_9h or not isinstance(dt_brt, datetime.datetime):
            return 0.0
        if dt_brt.hour == 9:
            return float(self.bonus_conv_9h)
        return 0.0

    def acrescimo_conviccao_falsas_entradas(self, dt_brt=None):
        if not self.ativar_filtro_falsas_entradas or not self.historico_falsas_entradas:
            return 0.0

        data_str = dt_brt.strftime("%d/%m/%Y") if isinstance(dt_brt, datetime.datetime) else None
        hora_cheia = dt_brt.hour if isinstance(dt_brt, datetime.datetime) else None

        qtd_dia = len(self._falsas_no_dia(data_str)) if data_str else 0
        qtd_hora = len(self._falsas_na_hora_no_dia(data_str, hora_cheia)) if (data_str and hora_cheia is not None) else 0

        if qtd_hora >= 1 or qtd_dia >= self.min_falsas_para_cautela:
            return float(self.bonus_conv_falsa_entrada)
        return 0.0

    def registrar_falsa_entrada(
        self,
        simbolo,
        direcao,
        confianca,
        prob_bruta=None,
        regime="DESCONHECIDO",
        dt_brt=None,
        preco_entrada=None,
        preco_saida=None,
        quarentena=False,
    ):
        dt_ref = dt_brt if isinstance(dt_brt, datetime.datetime) else datetime.datetime.now()
        variacao_pct = None
        if preco_entrada is not None and preco_saida is not None and preco_entrada != 0:
            variacao_pct = ((preco_saida - preco_entrada) / preco_entrada) * 100.0

        registro = {
            "grupo": self.nome_grupo,
            "data_pregao": dt_ref.strftime("%d/%m/%Y"),
            "horario_brt": dt_ref.strftime("%H:%M"),
            "hora_cheia": dt_ref.hour,
            "simbolo": simbolo,
            "direcao": direcao,
            "confianca": round(float(confianca), 2),
            "prob_bruta": round(float(prob_bruta), 4) if prob_bruta is not None else None,
            "regime": regime,
            "preco_entrada": preco_entrada,
            "preco_saida": preco_saida,
            "variacao_pct": round(variacao_pct, 4) if variacao_pct is not None else None,
            "quarentena": bool(quarentena),
        }
        self.historico_falsas_entradas.append(registro)
        return registro

    def atingiu_limite_diario(self):
        return self.ops_dia >= self.max_ops_dia or self.losses_dia >= self.max_losses_dia

    def obter_limiares_ativo(self, simbolo):
        cfg = self.carteira.get(simbolo, {})
        base_compra = float(cfg.get("limiar_compra", self.limiar_compra_base))
        base_venda = float(cfg.get("limiar_venda", self.limiar_venda_base))
        acrescimo = (self.losses_dia * self.escalonamento_loss_dia) / 100.0
        lim_compra = min(0.85, base_compra + acrescimo)
        lim_venda = max(0.15, base_venda - acrescimo)
        return lim_compra, lim_venda

    def _chamar_historico(self, coletor, cfg, num_velas_m5, data_corte):
        if cfg.get("usar_macro") and hasattr(coletor, "obter_historico_contexto_macro"):
            kwargs = {"ativos_macro": cfg["ancoras"], "num_velas_m5": num_velas_m5}
            if data_corte is not None:
                kwargs["data_corte"] = data_corte
            try:
                return coletor.obter_historico_contexto_macro(**kwargs)
            except TypeError:
                kwargs.pop("data_corte", None)
                return coletor.obter_historico_contexto_macro(**kwargs)

        kwargs = {"num_velas_m5": num_velas_m5, "usar_estacionarias": True}
        if data_corte is not None:
            kwargs["data_corte"] = data_corte
        try:
            return coletor.obter_historico_multitimeframe(**kwargs)
        except TypeError:
            kwargs.pop("data_corte", None)
            return coletor.obter_historico_multitimeframe(**kwargs)

    def treinar_carteira(self, data_corte_mt5=None, num_velas_m5=18000, min_velas=8500, seed=42, verbose_treino=0, salvar_modelo=True):
        self.modelos.clear()
        self.coletores.clear()

        for idx, (simbolo, cfg) in enumerate(self.carteira.items()):
            coletor = DadosMT5(
                simbolo=simbolo,
                tamanho_janela=self.tamanho_janela,
                horizonte_velas=self.horizonte_velas,
            )
            X, y = self._chamar_historico(coletor, cfg, num_velas_m5, data_corte_mt5)

            if X is None or len(X) < min_velas:
                qtd = len(X) if X is not None else 0
                print(f"⚠️ [{self.nome_grupo} | {simbolo}] Histórico insuficiente ({qtd} velas) — ignorado.")
                continue

            # FASE 2 (Ginga, 2026-12-05): usar ModeloCNN.treinar em vez de
            # cnn.model.fit direto. O metodo proprio aplica embargo de 6 velas
            # entre treino e validacao, peso temporal crescente e preenche
            # ultimo_resumo_treino. Antes, o fit direto ignorava tudo isso.
            seed_ativo = int(seed) + idx
            cnn = ModeloCNN(tamanho_janela=self.tamanho_janela, num_features=X.shape[2], seed=seed_ativo)
            fixar_semente(seed_ativo)
            hist = cnn.treinar(X, y, epochs=30, batch_size=64)

            resumo = cnn.ultimo_resumo_treino or {}
            melhor_val_acc = float(resumo.get("melhor_val_acc") or 0.0)
            epocas_rodadas = int(resumo.get("epocas") or 0)
            piso_pct = float(cfg.get("limiar_compra", self.limiar_compra_base)) * 100.0
            print(f"✅ [{self.nome_grupo} | {simbolo}] Treinado ({epocas_rodadas} épocas | Val Acc: {melhor_val_acc:.1f}% | Piso: {piso_pct:.1f}%)")

            # FASE 2: salvar modelo + scalers + metadata, para o treino ser
            # reproduzivel e auditavel. Antes, o modelo so existia em memoria
            # e sumia se o processo caisse. O save nao pode derrubar o treino.
            # FASE 2b: na simulacao (22 dias x 4 ativos) salvar a cada dia
            # geraria ~88 conjuntos de arquivos. O simulador passa
            # salvar_modelo=False; o treino ao vivo mantem o padrao True.
            if salvar_modelo:
                try:
                    self._salvar_modelo_treinado(simbolo, cnn, coletor, data_corte_mt5)
                except Exception as exc:
                    print(f"⚠️ [{self.nome_grupo} | {simbolo}] Falha ao salvar modelo (treino mantido em memória): {exc}")

            self.coletores[simbolo] = coletor
            self.modelos[simbolo] = cnn

        return len(self.modelos) > 0

    def _salvar_modelo_treinado(self, simbolo, cnn, coletor, data_corte_mt5=None):
        """Salva .keras, scalers (pickle) e metadata JSON por ativo."""
        diretorio_atual = os.path.dirname(os.path.abspath(__file__))
        pasta_modelos = os.path.join(diretorio_atual, "modelos")
        os.makedirs(pasta_modelos, exist_ok=True)
        carimbo = datetime.datetime.now().strftime("%Y%m%d_%H%M")
        prefixo = os.path.join(pasta_modelos, f"{simbolo}_{carimbo}")

        cnn.model.save(prefixo + ".keras")
        scalers = {
            "scaler_m5": coletor.scaler_m5,
            "scaler_m1": coletor.scaler_m1,
            "scaler_m10": coletor.scaler_m10,
            "scaler_inst_m5": coletor.scaler_inst_m5,
            "scalers_macro": dict(getattr(coletor, "scalers_macro", {}) or {}),
        }
        with open(prefixo + "_scalers.pkl", "wb") as f:
            pickle.dump(scalers, f)

        cnn.salvar_metadados_json(prefixo + "_metadata.json", extra={
            "simbolo": simbolo,
            "grupo": self.nome_grupo,
            "data_corte_mt5": data_corte_mt5.isoformat() if data_corte_mt5 is not None else None,
            "arquivo_modelo": os.path.basename(prefixo + ".keras"),
            "arquivo_scalers": os.path.basename(prefixo + "_scalers.pkl"),
        })
        print(f"💾 [{self.nome_grupo} | {simbolo}] Modelo salvo em: {prefixo}.keras")
        return prefixo

    def _janela_valida(self, janela, num_features_esperado=None):
        if janela is None:
            return None
        arr = np.asarray(janela)
        if arr.ndim != 2 or arr.shape[0] < self.tamanho_janela:
            return None
        arr = arr[-self.tamanho_janela:]
        if num_features_esperado is not None and arr.shape[1] != num_features_esperado:
            return None
        if np.isnan(arr).any() or np.isinf(arr).any():
            return None
        return arr

    def montar_janela_ao_vivo(self, simbolo, rates_m5=None, rates_m1=None, rates_m10=None, rates_externos=None):
        coletor = self.coletores.get(simbolo)
        modelo = self.modelos.get(simbolo)
        cfg = self.carteira.get(simbolo, {})
        if coletor is None or modelo is None:
            return None

        num_feat_esperado = None
        if hasattr(modelo, "model") and getattr(modelo.model, "input_shape", None):
            num_feat_esperado = modelo.model.input_shape[-1]

        usar_macro = bool(cfg.get("usar_macro", False))
        ancoras_macro = getattr(coletor, "ativos_macro_ativos", None) or cfg.get("ancoras", ())

        if usar_macro and hasattr(coletor, "obter_ultima_janela_contexto_macro"):
            try:
                j_macro = coletor.obter_ultima_janela_contexto_macro(ativos_macro=ancoras_macro)
                j_ok = self._janela_valida(j_macro, num_feat_esperado)
                if j_ok is not None:
                    return j_ok
            except Exception:
                pass

        if hasattr(coletor, "obter_ultima_janela_multitimeframe"):
            try:
                j_mtf = coletor.obter_ultima_janela_multitimeframe(usar_estacionarias=True)
                j_ok = self._janela_valida(j_mtf, num_feat_esperado)
                if j_ok is not None:
                    return j_ok
            except Exception:
                pass

        if rates_m5 is None or rates_m1 is None or rates_m10 is None:
            return None

        try:
            df_m5 = coletor._adicionar_indicadores(pd.DataFrame(rates_m5))
            df_m1 = coletor._adicionar_indicadores(pd.DataFrame(rates_m1))
            df_m10 = coletor._adicionar_indicadores(pd.DataFrame(rates_m10))

            cols_usar = getattr(coletor, "features_estacionarias", None)
            try:
                df_fundido = coletor._alinhar_timeframes(
                    df_m5,
                    df_m1,
                    df_m10,
                    treinar_scalers=False,
                    cols_usar=cols_usar,
                )
            except TypeError:
                df_fundido = coletor._alinhar_timeframes(df_m5, df_m1, df_m10)

            if usar_macro and ancoras_macro:
                if not isinstance(rates_externos, dict):
                    return None
                for ativo_ext in ancoras_macro:
                    r_ext = rates_externos.get(ativo_ext)
                    if r_ext is None:
                        return None
                    try:
                        df_macro = coletor._preparar_bloco_macro(
                            pd.DataFrame(r_ext),
                            ativo_ext,
                            treinar_scaler=False,
                        )
                    except TypeError:
                        df_macro = coletor._preparar_bloco_macro(pd.DataFrame(r_ext), ativo_ext)

                    if df_macro is None or df_macro.empty:
                        return None

                    if "time" in df_fundido.columns and "time" in df_macro.columns:
                        df_fundido = pd.merge_asof(
                            df_fundido.sort_values("time"),
                            df_macro.sort_values("time"),
                            on="time",
                            direction="backward",
                        )

            df_limpo = df_fundido.dropna().reset_index(drop=True)
            if len(df_limpo) < self.tamanho_janela:
                return None

            cols_feat = [c for c in df_limpo.columns if c not in ["time", "dt_sinal_mt5", "target", "alvo"]]
            if num_feat_esperado is not None and len(cols_feat) != num_feat_esperado:
                cols_feat = cols_feat[-num_feat_esperado:]

            return self._janela_valida(df_limpo[cols_feat].values[-self.tamanho_janela:], num_feat_esperado)
        except Exception as e:
            print(f"⚠️ [{self.nome_grupo} | {simbolo}] Falha ao montar janela ao vivo: {e}")
            return None

    def _noticia_bloqueia(self, fn, dt_brt):
        try:
            res = fn.verificar_bloqueio(dt_brt)
        except TypeError:
            res = fn.verificar_bloqueio()
        if isinstance(res, tuple):
            return bool(res[0])
        return bool(res)

    def _consultar_contexto_macro_noticias(self, dt_brt):
        simbolos = tuple(self.carteira.keys())
        fn_ref = self.filtro_noticias_global
        if fn_ref is not None and hasattr(fn_ref, "avaliar_contexto_macro_carteira"):
            return fn_ref.avaliar_contexto_macro_carteira(dt_atual_brt=dt_brt, simbolos=simbolos)

        contexto = {}
        for simbolo in simbolos:
            fn = self.filtros_noticias.get(simbolo)
            if fn is not None and hasattr(fn, "avaliar_contexto_macro_carteira"):
                res_par = fn.avaliar_contexto_macro_carteira(dt_atual_brt=dt_brt, simbolos=(simbolo,))
                contexto[simbolo] = res_par.get(simbolo, {"status": "LIVRE", "direcao_favorecida": None, "vies_liquido_par": 0, "motivo": None})
            elif fn is not None and self._noticia_bloqueia(fn, dt_brt):
                contexto[simbolo] = {"status": "BLOQUEIO_PRE_EVENTO", "direcao_favorecida": None, "vies_liquido_par": 0, "motivo": "Bloqueio janela notícia"}
            else:
                contexto[simbolo] = {"status": "LIVRE", "direcao_favorecida": None, "vies_liquido_par": 0, "motivo": None}
        return contexto

    def selecionar_melhor_entrada(self, candidatos, dt_brt):
        if self.atingiu_limite_diario():
            return None

        if isinstance(dt_brt, datetime.datetime) and dt_brt.hour in self.horas_bloqueadas:
            return None

        bonus_hora = self.acrescimo_conviccao_9h(dt_brt)
        bonus_fe = self.acrescimo_conviccao_falsas_entradas(dt_brt)
        contexto_noticias = self._consultar_contexto_macro_noticias(dt_brt) if self.ativar_noticias else {}
        aprovados = []

        for item in candidatos:
            simbolo = item["simbolo"]
            if simbolo not in self.modelos or simbolo in self.ativos_quarentena_dia:
                continue

            lim_compra_ativo, lim_venda_ativo = self.obter_limiares_ativo(simbolo)
            conf_min_ativo = max(lim_compra_ativo, 1.0 - lim_venda_ativo) * 100.0

            prob_bruta = float(self.modelos[simbolo].prever_proxima_vela(item["janela"]))

            if prob_bruta >= lim_compra_ativo:
                direcao = "COMPRAR"
                confianca = prob_bruta * 100.0
            elif prob_bruta <= lim_venda_ativo:
                direcao = "VENDER"
                confianca = (1.0 - prob_bruta) * 100.0
            else:
                continue

            ctx_not = contexto_noticias.get(simbolo, {"status": "LIVRE", "direcao_favorecida": None, "vies_liquido_par": 0, "motivo": None})
            status_not = ctx_not.get("status", "LIVRE")
            dir_fav_not = ctx_not.get("direcao_favorecida")
            vies_liq_not = int(ctx_not.get("vies_liquido_par", 0))
            bonus_score_not = 0.0
            reducao_piso_not = 0.0
            exigir_alinhamento_m15 = False

            if self.ativar_noticias:
                if status_not == "BLOQUEIO_PRE_EVENTO":
                    self.bloq_noticias_dia += 1
                    continue

                if status_not == "VIES_CONFIRMADO" and dir_fav_not in ("COMPRAR", "VENDER"):
                    if direcao != dir_fav_not:
                        self.bloq_vies_noticias_dia += 1
                        continue
                    bonus_score_not = self.bonus_vies_noticia_score
                    reducao_piso_not = self.reducao_piso_vies_noticia

                elif status_not == "QUARENTENA_POS_CHOQUE":
                    atr_r_chk = item.get("atr_ratio", np.nan)
                    if not np.isnan(atr_r_chk) and atr_r_chk > self.atr_ratio_max_pos_choque:
                        self.bloq_noticias_dia += 1
                        continue
                    exigir_alinhamento_m15 = True

            conf_min_exigida = max(51.0, conf_min_ativo + bonus_hora + bonus_fe - reducao_piso_not)

            if confianca < conf_min_exigida or confianca > self.confianca_max_teto:
                continue

            atr_ratio = item.get("atr_ratio", np.nan)
            if self.ativar_atr_guard and not np.isnan(atr_ratio):
                if atr_ratio < self.atr_ratio_min or atr_ratio > self.atr_ratio_max:
                    self.bloq_atr_dia += 1
                    continue

            losses_seq = self.losses_seguidos_por_ativo.get(simbolo, 0)
            score_ranking = confianca + bonus_score_not - (losses_seq * self.penalidade_loss_ativo)

            candidato_ok = dict(item)
            candidato_ok["grupo"] = self.nome_grupo
            candidato_ok["direcao"] = direcao
            candidato_ok["confianca"] = confianca
            candidato_ok["piso_ativo"] = conf_min_ativo
            candidato_ok["reducao_piso_noticia"] = reducao_piso_not
            candidato_ok["score_ranking"] = score_ranking
            candidato_ok["prob_bruta"] = prob_bruta
            candidato_ok["status_noticia"] = status_not
            candidato_ok["vies_noticia_par"] = vies_liq_not
            candidato_ok["motivo_noticia"] = ctx_not.get("motivo")
            candidato_ok["exigir_alinhamento_m15"] = exigir_alinhamento_m15
            aprovados.append(candidato_ok)

        if not aprovados:
            return None

        aprovados.sort(key=lambda x: x["score_ranking"], reverse=True)
        return aprovados[0]

    def registrar_resultado(self, simbolo, acertou, janela=None, subiu_real=None, meta_falsa_entrada=None):
        self.ops_dia += 1
        if acertou:
            self.wins_dia += 1
            self.losses_seguidos_por_ativo[simbolo] = 0
            return False

        self.losses_dia += 1
        seq = self.losses_seguidos_por_ativo.get(simbolo, 0) + 1
        self.losses_seguidos_por_ativo[simbolo] = seq
        entrou_quarentena = seq >= self.max_losses_seguidos_ativo
        if entrou_quarentena:
            self.ativos_quarentena_dia.add(simbolo)

        meta = meta_falsa_entrada if isinstance(meta_falsa_entrada, dict) else {}
        self.registrar_falsa_entrada(
            simbolo=simbolo,
            direcao=meta.get("direcao", "DESCONHECIDA"),
            confianca=meta.get("confianca", 0.0),
            prob_bruta=meta.get("prob_bruta"),
            regime=meta.get("regime", "DESCONHECIDO"),
            dt_brt=meta.get("dt_brt"),
            preco_entrada=meta.get("preco_entrada"),
            preco_saida=meta.get("preco_saida"),
            quarentena=entrou_quarentena,
        )
        return entrou_quarentena

    def registrar_operacao_live(
        self,
        simbolo,
        direcao,
        confianca,
        resultado,
        status_execucao="EXECUTADO",
        prob_bruta=None,
        regime="DESCONHECIDO",
        dt_brt=None,
        preco_entrada=None,
        preco_saida=None,
        rsi=None,
        dist_sma21=None,
        atr_ratio=None,
        spread_pontos=None,
        tempo_execucao_ms=None,
        motivo_bloqueio=None,
    ):
        dt_ref = dt_brt if isinstance(dt_brt, datetime.datetime) else datetime.datetime.now()
        variacao_pct = None
        if preco_entrada is not None and preco_saida is not None and preco_entrada != 0:
            variacao_pct = ((preco_saida - preco_entrada) / preco_entrada) * 100.0

        registro = {
            "modo": "LIVE",
            "grupo": self.nome_grupo,
            "data_pregao": dt_ref.strftime("%d/%m/%Y"),
            "horario_brt": dt_ref.strftime("%H:%M:%S"),
            "hora_cheia": dt_ref.hour,
            "simbolo": simbolo,
            "direcao": direcao,
            "confianca": round(float(confianca), 2),
            "prob_bruta": round(float(prob_bruta), 4) if prob_bruta is not None else None,
            "regime": regime,
            "status_execucao": status_execucao,
            "resultado": str(resultado).upper(),
            "preco_entrada": preco_entrada,
            "preco_saida": preco_saida,
            "variacao_pct": round(variacao_pct, 4) if variacao_pct is not None else None,
            "rsi": round(float(rsi), 2) if rsi is not None else None,
            "dist_sma21": round(float(dist_sma21), 6) if dist_sma21 is not None else None,
            "atr_ratio": round(float(atr_ratio), 3) if atr_ratio is not None else None,
            "spread_pontos": int(spread_pontos) if spread_pontos is not None else None,
            "tempo_execucao_ms": round(float(tempo_execucao_ms), 2) if tempo_execucao_ms is not None else None,
            "motivo_bloqueio": motivo_bloqueio,
        }
        self.repo_telemetria.salvar_operacao_live(registro)
        return registro

    def buscar_historico_live(self):
        return self.repo_telemetria.buscar_historico_live()