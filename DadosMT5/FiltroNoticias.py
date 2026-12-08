import os
import re
import glob
import json
import time
import datetime
import urllib.request
from zoneinfo import ZoneInfo
import pandas as pd

try:
    import holidays as py_holidays
except ImportError:
    py_holidays = None

DIRETORIO_ATUAL = os.path.dirname(os.path.abspath(__file__))
FUSO_BRT = ZoneInfo("America/Sao_Paulo")
FUSO_UTC = datetime.timezone.utc


class FiltroNoticias:
    """
    Camada 1: Filtro de Calendário Econômico & Viés Macro Cruzado.
    Bloqueia novas operações dentro da janela [minutos_antes, minutos_depois]
    ao redor de eventos macroeconômicos filtrados por impacto, detecta efeito
    contágio entre moedas pivô (USD/EUR) e calcula o viés direcional pós-notícia
    (actual vs forecast) para toda a carteira simultaneamente.
    """

    URL_FEED_SEMANAL = "https://nfs.faireconomy.media/ff_calendar_thisweek.json"

    # Cache compartilhado entre todas as instâncias no mesmo processo (evita HTTP 429)
    _CACHE_HTTP_COMPARTILHADO = {}
    _ULTIMO_ERRO_429_TS = {}
    _COOLDOWN_429_SEG = 90.0

    MOEDA_PARA_PAIS_FERIADO = {
        "USD": "US",
        "JPY": "JP",
        "EUR": "DE",
        "GBP": "GB",
        "CAD": "CA",
        "AUD": "AU",
        "NZD": "NZ",
        "CHF": "CH",
    }

    # Indicadores em que um valor ACIMA do esperado ENFRAQUECE a moeda
    PALAVRAS_INDICADOR_INVERSO = (
        "unemployment",
        "jobless",
        "claims",
        "desemprego",
        "seguro-desemprego",
    )

    def __init__(
        self,
        moedas=("USD", "JPY", "EUR", "GBP", "AUD"),
        minutos_antes=30,
        minutos_depois=30,
        janela_pos_vies_min=45,
        caminho_cache=None,
        caminho_fallback_local=None,
        bloquear_feriados=True,
        impactos_bloqueados=("high", "holiday"),
        fuso_padrao_sem_tz=None,
        urls_extras=None,
        caminhos_bases_extras=None,
        diretorio_snapshots=None,
        incluir_feriados_oficiais=True,
    ):
        self.moedas = {m.strip().upper() for m in moedas}
        self.minutos_antes = datetime.timedelta(minutes=minutos_antes)
        self.minutos_depois = datetime.timedelta(minutes=minutos_depois)
        self.janela_pos_vies = datetime.timedelta(minutes=janela_pos_vies_min)
        self.caminho_cache = caminho_cache or os.path.join(DIRETORIO_ATUAL, "cache_noticias.json")
        self.caminho_fallback_local = caminho_fallback_local or os.path.join(DIRETORIO_ATUAL, "historico_noticias.csv")
        self.bloquear_feriados = bloquear_feriados
        self.impactos_bloqueados = {imp.strip().lower() for imp in impactos_bloqueados}
        self.fuso_padrao_sem_tz = fuso_padrao_sem_tz or FUSO_BRT
        self.urls_extras = list(urls_extras) if urls_extras else []
        self.caminhos_bases_extras = list(caminhos_bases_extras) if caminhos_bases_extras else []
        self.diretorio_snapshots = diretorio_snapshots or os.path.join(DIRETORIO_ATUAL, "snapshots_calendario")
        self.incluir_feriados_oficiais = incluir_feriados_oficiais
        self.eventos_brt = []

    def _normalizar_para_brt_naive(self, dt_valor):
        """Converte string, timestamp ou datetime para datetime naive em BRT."""
        if dt_valor is None or (isinstance(dt_valor, float) and pd.isna(dt_valor)):
            return None
        ts = pd.to_datetime(dt_valor, errors="raise")
        if isinstance(ts, pd.Timestamp):
            if ts.tzinfo is not None:
                dt_brt = ts.tz_convert(FUSO_BRT).to_pydatetime()
            else:
                dt_com_tz = ts.tz_localize(self.fuso_padrao_sem_tz)
                dt_brt = dt_com_tz.tz_convert(FUSO_BRT).to_pydatetime()
        else:
            dt_brt = ts
        return dt_brt.replace(tzinfo=None)

    def _normalizar_impacto(self, valor):
        imp = str(valor or "").strip().lower()
        mapa = {
            "feriado": "holiday",
            "alto": "high",
            "médio": "medium",
            "medio": "medium",
            "baixo": "low",
        }
        return mapa.get(imp, imp)

    def _parsear_valor_economico(self, valor):
        """Converte strings como '225K', '3.4%', '-0.2B' ou '1.8M' em float puro."""
        if valor is None or (isinstance(valor, float) and pd.isna(valor)):
            return None
        txt = str(valor).strip().upper()
        if not txt or txt in ("NAN", "NONE", "NULL", "-", "N/A"):
            return None

        multiplicador = 1.0
        if txt.endswith("K"):
            multiplicador = 1e3
            txt = txt[:-1]
        elif txt.endswith("M"):
            multiplicador = 1e6
            txt = txt[:-1]
        elif txt.endswith("B"):
            multiplicador = 1e9
            txt = txt[:-1]
        elif txt.endswith("%"):
            txt = txt[:-1]

        txt = re.sub(r"[^0-9.\-+]", "", txt)
        if not txt or txt in ("-", "+", "."):
            return None
        try:
            return float(txt) * multiplicador
        except ValueError:
            return None

    def _inferir_polaridade_titulo(self, titulo):
        """Retorna -1 se alta do indicador enfraquece a moeda (ex.: desemprego), senão +1."""
        t = str(titulo or "").lower()
        for termo in self.PALAVRAS_INDICADOR_INVERSO:
            if termo in t:
                return -1
        return 1

    def _calcular_vies_evento(self, titulo, actual_raw, forecast_raw):
        """
        Calcula o viés econômico da moeda:
          +1 = dado fortalece a moeda
          -1 = dado enfraquece a moeda
           0 = neutro ou actual ainda não divulgado
        """
        val_act = self._parsear_valor_economico(actual_raw)
        val_for = self._parsear_valor_economico(forecast_raw)
        if val_act is None or val_for is None:
            return 0, 0.0

        diff = val_act - val_for
        escala = max(abs(val_for), 1e-6)
        desvio_rel = diff / escala

        # Ignora ruído microscópico (< 1% de desvio relativo)
        if abs(desvio_rel) < 0.01:
            return 0, round(float(desvio_rel), 4)

        polaridade = self._inferir_polaridade_titulo(titulo)
        sinal = 1 if diff > 0 else -1
        vies = sinal * polaridade
        return int(vies), round(float(desvio_rel * polaridade), 4)

    def _chave_deduplicacao(self, ev):
        dt_str = ev["dt_brt"].strftime("%Y-%m-%d %H:%M")
        titulo_limpo = " ".join(str(ev.get("titulo", "")).strip().lower().split())
        return (dt_str, ev.get("moeda", ""), ev.get("tipo", ""), titulo_limpo)

    def _mesclar_eventos(self, novos_eventos, substituir=False):
        if substituir:
            self.eventos_brt = []

        indice_existentes = {self._chave_deduplicacao(ev): idx for idx, ev in enumerate(self.eventos_brt)}
        for ev in novos_eventos:
            chave = self._chave_deduplicacao(ev)
            if chave not in indice_existentes:
                indice_existentes[chave] = len(self.eventos_brt)
                self.eventos_brt.append(ev)
            else:
                # Atualiza evento existente caso a nova fonte traga actual/vies divulgado
                idx_ant = indice_existentes[chave]
                if ev.get("vies_moeda", 0) != 0 and self.eventos_brt[idx_ant].get("vies_moeda", 0) == 0:
                    self.eventos_brt[idx_ant] = ev

        self.eventos_brt.sort(key=lambda x: x["dt_brt"])

    def _extrair_eventos_feed(self, dados_brutos):
        """Converte payloads de feed ou listas normalizadas em eventos BRT com viés econômico."""
        if not isinstance(dados_brutos, list):
            return []

        eventos = []
        for item in dados_brutos:
            if not isinstance(item, dict):
                continue

            impacto = self._normalizar_impacto(item.get("impact", item.get("tipo", "")))
            moeda = str(item.get("country", item.get("moeda", ""))).strip().upper()
            data_iso = (
                item.get("date")
                or item.get("data_hora_brt")
                or item.get("dt_brt")
                or item.get("datetime")
                or item.get("time")
            )

            eh_feriado = impacto == "holiday"
            if eh_feriado and not self.bloquear_feriados:
                continue

            if not data_iso or moeda not in self.moedas:
                continue

            if impacto not in self.impactos_bloqueados:
                continue

            try:
                dt_brt = self._normalizar_para_brt_naive(data_iso)
                if dt_brt is None:
                    continue
                titulo = str(item.get("title") or item.get("titulo") or item.get("event") or "Evento Econômico").strip()
                actual_raw = item.get("actual")
                forecast_raw = item.get("forecast")
                previous_raw = item.get("previous")

                if eh_feriado:
                    vies_moeda, desvio_rel = 0, 0.0
                else:
                    vies_moeda, desvio_rel = self._calcular_vies_evento(titulo, actual_raw, forecast_raw)
                    if vies_moeda == 0 and item.get("vies_moeda") is not None:
                        try:
                            vies_moeda = int(item.get("vies_moeda") or 0)
                        except (ValueError, TypeError):
                            vies_moeda = 0

                eventos.append({
                    "dt_brt": dt_brt,
                    "moeda": moeda,
                    "titulo": titulo,
                    "tipo": "holiday" if eh_feriado else "noticia",
                    "actual": None if actual_raw is None or (isinstance(actual_raw, float) and pd.isna(actual_raw)) else str(actual_raw).strip(),
                    "forecast": None if forecast_raw is None or (isinstance(forecast_raw, float) and pd.isna(forecast_raw)) else str(forecast_raw).strip(),
                    "previous": None if previous_raw is None or (isinstance(previous_raw, float) and pd.isna(previous_raw)) else str(previous_raw).strip(),
                    "vies_moeda": vies_moeda,
                    "desvio_rel": desvio_rel,
                })
            except (ValueError, TypeError):
                continue

        return eventos

    def _gerar_feriados_oficiais(self, anos):
        if not self.bloquear_feriados or not self.incluir_feriados_oficiais or py_holidays is None or not anos:
            return []

        eventos_feriado = []
        for moeda in self.moedas:
            codigo_pais = self.MOEDA_PARA_PAIS_FERIADO.get(moeda)
            if not codigo_pais:
                continue
            try:
                cal = py_holidays.country_holidays(codigo_pais, years=sorted(set(anos)))
            except Exception:
                continue

            for dt_feriado, nome_feriado in cal.items():
                eventos_feriado.append({
                    "dt_brt": datetime.datetime(dt_feriado.year, dt_feriado.month, dt_feriado.day, 0, 0, 0),
                    "moeda": moeda,
                    "titulo": str(nome_feriado),
                    "tipo": "holiday",
                    "actual": None,
                    "forecast": None,
                    "previous": None,
                    "vies_moeda": 0,
                    "desvio_rel": 0.0,
                })

        return eventos_feriado

    def registrar_feriados_anos(self, anos):
        """Garante o carregamento dos feriados oficiais para uma lista de anos."""
        eventos_fer = self._gerar_feriados_oficiais(anos)
        if eventos_fer:
            self._mesclar_eventos(eventos_fer, substituir=False)
        return len(eventos_fer)

    def _salvar_snapshot_semanal(self, dados_brutos):
        if not dados_brutos or not self.diretorio_snapshots:
            return
        try:
            os.makedirs(self.diretorio_snapshots, exist_ok=True)
            agora_brt = datetime.datetime.now(FUSO_BRT)
            ano, semana, _ = agora_brt.isocalendar()
            nome_arquivo = f"calendario_{ano}-W{semana:02d}.json"
            caminho_snap = os.path.join(self.diretorio_snapshots, nome_arquivo)
            with open(caminho_snap, "w", encoding="utf-8") as f:
                json.dump(dados_brutos, f, ensure_ascii=False, indent=2)
        except OSError:
            pass

    def _persistir_historico_csv(self):
        """Mescla e salva todos os eventos carregados no CSV local para retenção histórica."""
        if not self.caminho_fallback_local or not self.eventos_brt:
            return
        try:
            linhas = [
                {
                    "data_hora_brt": ev["dt_brt"].strftime("%Y-%m-%d %H:%M:%S"),
                    "moeda": ev["moeda"],
                    "impacto": "holiday" if ev.get("tipo") == "holiday" else "high",
                    "titulo": ev["titulo"],
                    "actual": ev.get("actual") or "",
                    "forecast": ev.get("forecast") or "",
                    "previous": ev.get("previous") or "",
                    "vies_moeda": int(ev.get("vies_moeda", 0)),
                }
                for ev in self.eventos_brt
            ]
            df_novo = pd.DataFrame(linhas).drop_duplicates(
                subset=["data_hora_brt", "moeda", "impacto", "titulo"]
            )
            df_novo.to_csv(self.caminho_fallback_local, index=False, encoding="utf-8")
        except OSError:
            pass

    def carregar_snapshots_acumulados(self, substituir=False):
        """Carrega todos os snapshots semanais JSON salvos em snapshots_calendario/."""
        if not self.diretorio_snapshots or not os.path.isdir(self.diretorio_snapshots):
            return 0

        arquivos = sorted(glob.glob(os.path.join(self.diretorio_snapshots, "*.json")))
        carregados = 0
        for idx, arq in enumerate(arquivos):
            if self.carregar_historico_json(arq, substituir=(substituir and idx == 0)):
                carregados += 1
        return carregados

    def _baixar_json_url(self, url, timeout=10, forcar=False):
        agora = time.monotonic()

        cached = self._CACHE_HTTP_COMPARTILHADO.get(url)
        if cached is not None:
            ts_cache, payload_cache = cached
            ttl = 120.0 if forcar else 4 * 3600.0
            if (agora - ts_cache) < ttl:
                return payload_cache

        ts_429 = self._ULTIMO_ERRO_429_TS.get(url)
        if ts_429 is not None and (agora - ts_429) < self._COOLDOWN_429_SEG:
            raise RuntimeError("Cooldown ativo após HTTP 429 (Too Many Requests)")

        req = urllib.request.Request(
            url,
            headers={
                "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
                "Accept": "application/json,text/plain,*/*",
            },
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                dados = json.loads(resp.read().decode("utf-8"))
                self._CACHE_HTTP_COMPARTILHADO[url] = (time.monotonic(), dados)
                return dados
        except Exception as e:
            if "429" in str(e):
                self._ULTIMO_ERRO_429_TS[url] = time.monotonic()
            raise

    def _parsear_dados_feed(self, dados_brutos, substituir=True):
        eventos = self._extrair_eventos_feed(dados_brutos)
        anos = {ev["dt_brt"].year for ev in eventos}
        eventos.extend(self._gerar_feriados_oficiais(anos))
        self._mesclar_eventos(eventos, substituir=substituir)

    def _ler_cache_local(self):
        if not os.path.exists(self.caminho_cache):
            return None
        try:
            with open(self.caminho_cache, "r", encoding="utf-8") as f:
                return json.load(f)
        except (json.JSONDecodeError, OSError):
            return None

    def carregar_feed_ao_vivo(self, forcar_atualizacao=False, incluir_historico_local=True):
        dados_brutos = None
        veio_do_cache = False

        if not forcar_atualizacao and os.path.exists(self.caminho_cache):
            idade_seg = datetime.datetime.now().timestamp() - os.path.getmtime(self.caminho_cache)
            if idade_seg < 4 * 3600:
                dados_brutos = self._ler_cache_local()
                veio_do_cache = dados_brutos is not None

        if dados_brutos is None:
            try:
                dados_brutos = self._baixar_json_url(
                    self.URL_FEED_SEMANAL, timeout=10, forcar=forcar_atualizacao
                )
                with open(self.caminho_cache, "w", encoding="utf-8") as f:
                    json.dump(dados_brutos, f, ensure_ascii=False, indent=2)
                self._salvar_snapshot_semanal(dados_brutos)
            except Exception as e:
                if "Cooldown ativo" not in str(e):
                    print(f"⚠️ [FiltroNoticias] Falha ao baixar calendário econômico: {e}")
                dados_brutos = self._ler_cache_local()
                if dados_brutos is not None and "Cooldown ativo" not in str(e):
                    print("ℹ️ [FiltroNoticias] Usando cache de notícias local como fallback.")

        if dados_brutos is not None:
            self._parsear_dados_feed(dados_brutos, substituir=True)
        else:
            self._mesclar_eventos([], substituir=True)

        if not veio_do_cache or forcar_atualizacao:
            for url_extra in self.urls_extras:
                try:
                    dados_extra = self._baixar_json_url(
                        url_extra, timeout=10, forcar=forcar_atualizacao
                    )
                    self._parsear_dados_feed(dados_extra, substituir=False)
                except Exception as e:
                    if "Cooldown ativo" not in str(e):
                        print(f"⚠️ [FiltroNoticias] Falha ao consultar fonte extra '{url_extra}': {e}")

        if incluir_historico_local:
            self.carregar_snapshots_acumulados(substituir=False)
            if self.caminho_fallback_local and os.path.exists(self.caminho_fallback_local):
                self.carregar_historico(self.caminho_fallback_local, substituir=False)
            for base_extra in self.caminhos_bases_extras:
                self.carregar_historico(base_extra, substituir=False)

        ano_atual = datetime.datetime.now(FUSO_BRT).year
        self.registrar_feriados_anos([ano_atual])
        self._persistir_historico_csv()
        return len(self.eventos_brt) > 0

    def carregar_base_completa(self, data_inicio=None, data_fim=None, forcar_atualizacao=False):
        """
        Carrega feed ao vivo + cache + snapshots acumulados + bases históricas locais
        + feriados oficiais para todo o intervalo [data_inicio, data_fim].
        """
        self.carregar_feed_ao_vivo(forcar_atualizacao=forcar_atualizacao, incluir_historico_local=True)

        anos = {datetime.datetime.now(FUSO_BRT).year}
        if data_inicio is not None:
            anos.add(data_inicio.year)
        if data_fim is not None:
            anos.add(data_fim.year)
        self.registrar_feriados_anos(sorted(anos))
        self._persistir_historico_csv()
        return len(self.eventos_brt)

    def relatorio_cobertura(self, data_inicio, data_fim):
        """Retorna estatísticas de eventos carregados dentro de [data_inicio, data_fim]."""
        d_ini = data_inicio.date() if isinstance(data_inicio, datetime.datetime) else data_inicio
        d_fim = data_fim.date() if isinstance(data_fim, datetime.datetime) else data_fim

        no_periodo = [
            ev for ev in self.eventos_brt
            if d_ini <= ev["dt_brt"].date() <= d_fim
        ]
        noticias = [ev for ev in no_periodo if ev.get("tipo") == "noticia"]
        feriados = [ev for ev in no_periodo if ev.get("tipo") == "holiday"]
        com_vies = [ev for ev in noticias if ev.get("vies_moeda", 0) != 0]
        dias_cobertos = sorted({ev["dt_brt"].date() for ev in no_periodo})

        return {
            "total_base": len(self.eventos_brt),
            "no_periodo": len(no_periodo),
            "noticias_periodo": len(noticias),
            "feriados_periodo": len(feriados),
            "com_vies_periodo": len(com_vies),
            "dias_com_evento": len(dias_cobertos),
        }

    def carregar_historico_json(self, caminho_json, substituir=False):
        if not os.path.exists(caminho_json):
            return False

        try:
            with open(caminho_json, "r", encoding="utf-8") as f:
                dados = json.load(f)
        except (json.JSONDecodeError, OSError):
            return False

        if not isinstance(dados, list):
            return False

        self._parsear_dados_feed(dados, substituir=substituir)
        return True

    def carregar_historico_csv(self, caminho_csv, substituir=False):
        if not os.path.exists(caminho_csv):
            return False

        df = pd.read_csv(caminho_csv)
        if df.empty:
            if substituir:
                self._mesclar_eventos([], substituir=True)
            return True

        registros = df.to_dict(orient="records")
        self._parsear_dados_feed(registros, substituir=substituir)
        return True

    def carregar_historico(self, caminho_arquivo, substituir=False):
        ext = os.path.splitext(str(caminho_arquivo))[1].lower()
        if ext == ".json":
            return self.carregar_historico_json(caminho_arquivo, substituir=substituir)
        if ext == ".csv":
            return self.carregar_historico_csv(caminho_csv=caminho_csv, substituir=substituir) if False else self.carregar_historico_csv(caminho_arquivo, substituir=substituir)
        if os.path.exists(caminho_arquivo):
            if self.carregar_historico_json(caminho_arquivo, substituir=substituir):
                return True
            return self.carregar_historico_csv(caminho_arquivo, substituir=substituir)
        return False

    def avaliar_contexto_macro_carteira(self, dt_atual_brt=None, simbolos=("EURUSD", "AUDUSD", "GBPUSD", "USDJPY")):
        """
        Analisa cruzadamente todas as moedas da carteira e retorna, por par:
          - status: 'BLOQUEIO_PRE_EVENTO' | 'VIES_CONFIRMADO' | 'QUARENTENA_POS_CHOQUE' | 'LIVRE'
          - direcao_favorecida: 'COMPRAR' | 'VENDER' | None
          - vies_liquido_par: int (-2..+2)
          - motivo: str
        Janelas:
          - Pré-evento / impacto imediato: [dt_evento - minutos_antes, dt_evento + 5 min] -> BLOQUEIO
          - Pós-evento direcional: (dt_evento + 5 min, dt_evento + janela_pos_vies] -> VIES ou QUARENTENA
        """
        dt_ref = self._normalizar_para_brt_naive(dt_atual_brt or datetime.datetime.now(FUSO_BRT))
        resultado_pares = {
            s: {
                "status": "LIVRE",
                "direcao_favorecida": None,
                "vies_liquido_par": 0,
                "motivo": None,
            }
            for s in simbolos
        }
        if dt_ref is None:
            return resultado_pares

        # 1) Mapeia estado de cada moeda individualmente
        estado_moeda = {
            m: {"bloqueada": False, "vies_soma": 0, "pos_sem_actual": False, "motivos": []}
            for m in self.moedas
        }

        for ev in self.eventos_brt:
            moeda = ev.get("moeda")
            if moeda not in estado_moeda:
                continue

            if ev.get("tipo") == "holiday":
                if self.bloquear_feriados and ev["dt_brt"].date() == dt_ref.date():
                    estado_moeda[moeda]["bloqueada"] = True
                    estado_moeda[moeda]["motivos"].append(f"{moeda}-Feriado({ev['titulo']})")
                continue

            inicio_pre = ev["dt_brt"] - self.minutos_antes
            fim_choque = ev["dt_brt"] + datetime.timedelta(minutes=5)
            fim_pos = ev["dt_brt"] + self.janela_pos_vies

            if inicio_pre <= dt_ref <= fim_choque:
                estado_moeda[moeda]["bloqueada"] = True
                estado_moeda[moeda]["motivos"].append(f"{moeda}-{ev['titulo']}({ev['dt_brt'].strftime('%H:%M')})")
            elif fim_choque < dt_ref <= fim_pos:
                vies = int(ev.get("vies_moeda", 0))
                if vies != 0:
                    estado_moeda[moeda]["vies_soma"] += vies
                    sinal_txt = "+" if vies > 0 else "-"
                    estado_moeda[moeda]["motivos"].append(f"{moeda}[{sinal_txt}]:{ev['titulo']}")
                else:
                    estado_moeda[moeda]["pos_sem_actual"] = True
                    estado_moeda[moeda]["motivos"].append(f"{moeda}[CHOQUE_SEM_ACTUAL]:{ev['titulo']}")

        # 2) Projeta força relativa (Moeda Base - Moeda Cotação) em cada par da carteira
        for simbolo in simbolos:
            s_clean = str(simbolo).upper()
            if len(s_clean) < 6:
                continue
            base, cotacao = s_clean[:3], s_clean[3:6]
            est_b = estado_moeda.get(base, {"bloqueada": False, "vies_soma": 0, "pos_sem_actual": False, "motivos": []})
            est_c = estado_moeda.get(cotacao, {"bloqueada": False, "vies_soma": 0, "pos_sem_actual": False, "motivos": []})

            motivos_par = est_b["motivos"] + est_c["motivos"]
            motivo_str = " | ".join(motivos_par) if motivos_par else None

            if est_b["bloqueada"] or est_c["bloqueada"]:
                resultado_pares[simbolo] = {
                    "status": "BLOQUEIO_PRE_EVENTO",
                    "direcao_favorecida": None,
                    "vies_liquido_par": 0,
                    "motivo": motivo_str,
                }
                continue

            vies_liquido = est_b["vies_soma"] - est_c["vies_soma"]
            if vies_liquido != 0:
                dir_fav = "COMPRAR" if vies_liquido > 0 else "VENDER"
                resultado_pares[simbolo] = {
                    "status": "VIES_CONFIRMADO",
                    "direcao_favorecida": dir_fav,
                    "vies_liquido_par": int(vies_liquido),
                    "motivo": motivo_str,
                }
            elif est_b["pos_sem_actual"] or est_c["pos_sem_actual"]:
                resultado_pares[simbolo] = {
                    "status": "QUARENTENA_POS_CHOQUE",
                    "direcao_favorecida": None,
                    "vies_liquido_par": 0,
                    "motivo": motivo_str,
                }

        return resultado_pares

    def verificar_bloqueio(self, dt_atual_brt=None):
        dt_ref = self._normalizar_para_brt_naive(dt_atual_brt or datetime.datetime.now(FUSO_BRT))
        if dt_ref is None:
            return False, None

        for ev in self.eventos_brt:
            if ev.get("tipo") == "holiday":
                if not self.bloquear_feriados:
                    continue
                if ev["dt_brt"].date() == dt_ref.date():
                    return True, f"{ev['moeda']} - Feriado ({ev['titulo']})"
                continue

            inicio_bloq = ev["dt_brt"] - self.minutos_antes
            fim_bloq = ev["dt_brt"] + self.minutos_depois
            if inicio_bloq <= dt_ref <= fim_bloq:
                return True, f"{ev['moeda']} - {ev['titulo']} ({ev['dt_brt'].strftime('%H:%M')} BRT)"

        return False, None