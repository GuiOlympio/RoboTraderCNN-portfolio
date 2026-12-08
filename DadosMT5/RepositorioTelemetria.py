import os
import json
import tempfile


class RepositorioTelemetria:
    """Camada DAO para isolar leitura e escrita da telemetria (JSON agora, SQL no futuro)."""

    def __init__(self, diretorio_base=None):
        self.diretorio_base = diretorio_base or os.path.dirname(os.path.abspath(__file__))
        self.caminho_live = os.path.join(self.diretorio_base, "telemetria_live_cnn.json")
        self.caminho_backtest = os.path.join(self.diretorio_base, "telemetria_backtest_cnn.json")
        self.caminho_oficial = os.path.join(self.diretorio_base, "telemetria_sinais_cnn.json")

    def _ler_lista_json(self, caminho):
        if not os.path.exists(caminho):
            return []
        try:
            with open(caminho, "r", encoding="utf-8") as f:
                dados = json.load(f)
            return dados if isinstance(dados, list) else []
        except (json.JSONDecodeError, OSError):
            return []

    def _gravar_lista_json(self, caminho, registros):
        os.makedirs(os.path.dirname(caminho), exist_ok=True)
        fd, caminho_tmp = tempfile.mkstemp(dir=os.path.dirname(caminho), suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(registros, f, indent=2, ensure_ascii=False)
            os.replace(caminho_tmp, caminho)
        except Exception:
            if os.path.exists(caminho_tmp):
                os.remove(caminho_tmp)
            raise

    @staticmethod
    def _chave_unica(registro):
        return (
            registro.get("grupo"),
            registro.get("status_execucao", "EXECUTADO"),
            registro.get("data_pregao"),
            registro.get("horario_brt"),
            registro.get("simbolo"),
            registro.get("direcao"),
            registro.get("confianca"),
        )

    def _mesclar_registros(self, caminho, novos_registros, sobrescrever=False):
        existentes = [] if sobrescrever else self._ler_lista_json(caminho)
        chaves_vistas = {self._chave_unica(r) for r in existentes}

        adicionados = 0
        for item in novos_registros:
            chave = self._chave_unica(item)
            if chave not in chaves_vistas:
                chaves_vistas.add(chave)
                existentes.append(item)
                adicionados += 1

        self._gravar_lista_json(caminho, existentes)
        return adicionados, len(existentes)

    def salvar_operacao_live(self, registro):
        self._mesclar_registros(self.caminho_live, [registro], sobrescrever=False)

    def salvar_operacoes_backtest(self, registros, sobrescrever=False):
        return self._mesclar_registros(self.caminho_backtest, registros, sobrescrever=sobrescrever)

    def limpar_backtest(self):
        if os.path.exists(self.caminho_backtest):
            try:
                os.remove(self.caminho_backtest)
            except OSError:
                self._gravar_lista_json(self.caminho_backtest, [])

    def buscar_historico_live(self):
        return self._ler_lista_json(self.caminho_live)

    def buscar_historico_backtest(self):
        return self._ler_lista_json(self.caminho_backtest)

    def buscar_historico_oficial(self):
        return self._ler_lista_json(self.caminho_oficial)