import os
os.environ['PYTHONHASHSEED'] = '42'
os.environ['TF_DETERMINISTIC_OPS'] = '1'

import json
import random
import datetime
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import (
    Input, Conv1D, BatchNormalization, SpatialDropout1D,
    MaxPooling1D, Concatenate, Flatten, Dense, Dropout
)
from tensorflow.keras.regularizers import l2
from tensorflow.keras.losses import BinaryCrossentropy
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau

# =====================================================================
# REDE NEURAL CONVOLUCIONAL (CNN) MULTI-TIMEFRAME E MULTI-ESCALA
# =====================================================================
SEED_PADRAO = 42


def fixar_semente(seed=SEED_PADRAO):
    random.seed(seed)
    np.random.seed(seed)
    tf.keras.utils.set_random_seed(seed)
    try:
        tf.config.experimental.enable_op_determinism()
    except Exception:
        pass


class ModeloCNN:
    def __init__(self, tamanho_janela=30, num_features=46, seed=SEED_PADRAO):
        self.tamanho_janela = tamanho_janela
        self.num_features = num_features
        self.seed = seed
        self.ultimo_resumo_treino = None
        fixar_semente(self.seed)
        self.model = self._construir_modelo()

    def _construir_modelo(self):
        reg = l2(1.5e-4)
        entrada = Input(shape=(self.tamanho_janela, self.num_features))

        # Ramo Curto (kernel=3 -> 15 min): captura gatilhos imediatos de entrada
        ramo_curto = Conv1D(
            filters=20, kernel_size=3, padding="same",
            activation="relu", kernel_regularizer=reg
        )(entrada)
        ramo_curto = BatchNormalization()(ramo_curto)

        # Ramo Estrutural (kernel=7 -> 35 min): evita falso rompimento / violino
        ramo_medio = Conv1D(
            filters=20, kernel_size=7, padding="same",
            activation="relu", kernel_regularizer=reg
        )(entrada)
        ramo_medio = BatchNormalization()(ramo_medio)

        # Fusão multi-escala (40 canais) + regularização espacial
        x = Concatenate(axis=-1)([ramo_curto, ramo_medio])
        x = SpatialDropout1D(0.18)(x)
        x = MaxPooling1D(pool_size=2)(x)

        # Bloco 2: captura estrutura intermediária compactada em 5 blocos temporais
        x = Conv1D(
            filters=24, kernel_size=3, padding="same",
            activation="relu", kernel_regularizer=reg
        )(x)
        x = BatchNormalization()(x)
        x = MaxPooling1D(pool_size=3)(x)

        # Mantém a ordem cronológica compactada (5 x 24 = 120 valores)
        x = Flatten()(x)

        x = Dense(24, activation="relu", kernel_regularizer=reg)(x)
        x = Dropout(0.40)(x)

        saida = Dense(1, activation="sigmoid")(x)

        model = Model(inputs=entrada, outputs=saida)
        optimizer = Adam(learning_rate=2.5e-4)

        # label_smoothing=0.05 calibra probabilidades extremas (reduz falsos sinais de 74%-76%)
        model.compile(
            optimizer=optimizer,
            loss=BinaryCrossentropy(label_smoothing=0.05),
            metrics=["accuracy"]
        )
        return model

    def salvar_metadados_json(self, caminho_json, extra=None):
        """Salva métricas e configuração do último treino em JSON."""
        payload = {
            "tamanho_janela": self.tamanho_janela,
            "num_features": self.num_features,
            "seed": self.seed,
            "ultimo_treino": self.ultimo_resumo_treino,
            "atualizado_em": datetime.datetime.now().isoformat(),
        }
        if isinstance(extra, dict):
            payload.update(extra)

        with open(caminho_json, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, ensure_ascii=False)
        return True

    @staticmethod
    def carregar_metadados_json(caminho_json):
        """Carrega metadados de treino em JSON, se existirem."""
        if not os.path.exists(caminho_json):
            return None
        try:
            with open(caminho_json, "r", encoding="utf-8") as f:
                return json.load(f)
        except (json.JSONDecodeError, OSError):
            return None

    def treinar(self, X, y, epochs=30, batch_size=64):
        """
        Treina a rede respeitando a ordem cronológica na validação (últimos 20%)
        com embargo de 6 velas para evitar vazamento de horizonte entre treino e validação,
        aplicando peso progressivo maior para os padrões mais recentes do mercado.
        """
        fixar_semente(self.seed)

        corte_val = int(len(X) * 0.80)
        embargo = 6 if len(X) > 200 else 0
        X_train, y_train = X[:corte_val], y[:corte_val]
        X_val, y_val = X[corte_val + embargo:], y[corte_val + embargo:]

        # Peso temporal suave: 1.0 no início do histórico até 1.5 nas velas mais recentes
        pesos_treino = np.linspace(1.0, 1.5, len(X_train), dtype=np.float32)

        early_stop = EarlyStopping(
            monitor="val_loss",
            patience=6,
            restore_best_weights=True,
            verbose=1
        )

        reduce_lr = ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=2,
            min_lr=5e-5,
            verbose=0
        )

        print("🚀 Iniciando o treinamento da CNN (Multi-Escala 15m/35m + Calibrada)...")
        history = self.model.fit(
            X_train, y_train,
            sample_weight=pesos_treino,
            validation_data=(X_val, y_val),
            epochs=epochs,
            batch_size=batch_size,
            shuffle=True,
            callbacks=[early_stop, reduce_lr],
            verbose=1
        )

        hist_dict = history.history if history is not None else {}
        val_accs = hist_dict.get("val_accuracy", [])
        val_losses = hist_dict.get("val_loss", [])
        self.ultimo_resumo_treino = {
            "epocas": len(hist_dict.get("loss", [])),
            "melhor_val_acc": round(float(max(val_accs)) * 100.0, 2) if val_accs else None,
            "menor_val_loss": round(float(min(val_losses)), 5) if val_losses else None,
        }

        print("✅ Treinamento concluído!\n")
        return history

    def prever_proxima_vela(self, janela_atual):
        """Retorna a probabilidade (0.0 a 1.0) de o preço fechar em ALTA após 6 velas."""
        arr = np.asarray(janela_atual, dtype=np.float32)
        if arr.ndim == 2:
            arr = np.expand_dims(arr, axis=0)
        prob = self.model(arr, training=False).numpy()[0][0]
        return float(prob)