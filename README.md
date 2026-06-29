# Reconhecimento de Alfabeto em Libras

Projeto local em Python para reconhecer sinais estaticos do alfabeto em Libras usando webcam.

Este repositorio agora fica focado apenas em dois metodos locais:

1. **KNN com landmarks do MediaPipe**
   - Metodo recomendado.
   - Usa os 21 pontos da mao.
   - E mais leve e menos dependente do fundo da imagem.

2. **CNN com imagens e crop da mao**
   - Metodo alternativo.
   - Usa rede neural convolucional.
   - Usa MediaPipe para recortar a mao antes da predicao pela webcam.

## Estrutura do projeto

```text
IA-libras/
├── archive/
│   ├── train/
│   │   ├── A/
│   │   ├── B/
│   │   └── ...
│   └── test/
│       ├── A/
│       ├── B/
│       └── ...
├── modelo/
│   ├── libras_knn.xml
│   ├── labels.json
│   ├── libras_cnn.keras
│   └── labels_cnn.json
├── modelos_mediapipe/
│   └── hand_landmarker.task
├── src/
│   ├── hand_crop.py
│   ├── hand_features.py
│   ├── mediapipe_hands.py
│   └── model_paths.py
├── coletar_dados.py
├── treinar_modelo.py
├── tradutor_libras_tempo_real.py
├── treinar_cnn.py
├── tradutor_libras_cnn_tempo_real.py
└── requirements.txt
```

## O que cada pasta faz

- `archive/`
  - Guarda a base de imagens.
  - `archive/train/` contem imagens de treino.
  - `archive/test/` contem imagens de avaliacao.
  - Cada letra fica em uma subpasta propria, por exemplo `archive/train/A/`.

- `modelo/`
  - Guarda os modelos treinados.
  - `libras_knn.xml` e o modelo KNN.
  - `labels.json` guarda as letras e metricas do KNN.
  - `libras_cnn.keras` e o modelo CNN.
  - `labels_cnn.json` guarda as letras e metricas da CNN.

- `modelos_mediapipe/`
  - Guarda o arquivo local `hand_landmarker.task`.
  - Esse arquivo e usado para detectar a mao.

- `src/`
  - Guarda funcoes auxiliares usadas pelos scripts principais.
  - `hand_features.py` extrai e normaliza landmarks.
  - `hand_crop.py` recorta a mao para a CNN.
  - `mediapipe_hands.py` integra o projeto com o MediaPipe.

## Preparar o ambiente

Entre na pasta do projeto:

```bash
cd /Users/CharlieKuster/Documents/Unifesp/IA3/IA-libras
```

Ative o ambiente virtual:

```bash
source venv/bin/activate
```

Se ainda nao existir ambiente virtual:

```bash
python3 -m venv venv
source venv/bin/activate
```

Instale as dependencias:

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Confira se o arquivo abaixo existe:

```text
modelos_mediapipe/hand_landmarker.task
```

## Organizacao dos dados

A base deve ficar assim:

```text
archive/
├── train/
│   ├── A/
│   │   ├── 1.png
│   │   └── ...
│   ├── B/
│   └── ...
└── test/
    ├── A/
    │   ├── 1.png
    │   └── ...
    ├── B/
    └── ...
```

Regras importantes:

- O nome da pasta e o rotulo da classe.
- Nao misture letras diferentes na mesma pasta.
- Use as mesmas letras em `train` e `test`.
- Para letras parecidas, como `A/S` e `G/L`, colete mais exemplos.
- Varie iluminacao, distancia e posicao da mao na coleta.

## Coletar imagens pela webcam

Exemplo para coletar treino da letra `A`:

```bash
python coletar_dados.py A --split train --quantidade 300
```

Exemplo para coletar teste da letra `A`:

```bash
python coletar_dados.py A --split test --quantidade 100
```

Na janela de coleta:

- `espaco`: iniciar ou pausar.
- `q` ou `Esc`: sair.

## Metodo 1: KNN com landmarks

Este e o metodo recomendado para uso em webcam.

Ele detecta a mao com MediaPipe, extrai 21 pontos da mao, normaliza esses pontos e treina um KNN. Como o modelo aprende a geometria da mao, ele sofre menos com fundo diferente, iluminacao e ruido da camera.

Treinar:

```bash
python treinar_modelo.py --max-por-classe 400 --augmentacoes-camera 2
```

Rodar webcam:

```bash
python tradutor_libras_tempo_real.py --min-confidence 0.6 --suavizacao 5
```

Se a camera principal nao abrir:

```bash
python tradutor_libras_tempo_real.py --camera 1
```

Arquivos gerados pelo treino KNN:

```text
modelo/libras_knn.xml
modelo/labels.json
```

## Metodo 2: CNN com crop da mao

Este metodo treina uma rede neural convolucional usando as imagens da base.

Para reduzir o problema do fundo, a predicao em tempo real usa MediaPipe para localizar a mao e recortar somente a regiao da mao antes de enviar para a CNN.

Treinar CNN em modo medio:

```bash
python treinar_cnn.py
```

Esse comando usa por padrao:

```text
imagem: 128x128
batch: 64
epocas: ate 16
maximo por classe no treino: 500
maximo por classe no teste: 200
modelo: medio
```

Se quiser treinar mais rapido:

```bash
python treinar_cnn.py --model-size rapido --max-por-classe 250 --max-teste-por-classe 120 --epochs 10 --img-size 96
```

Se quiser treinar com mais qualidade, aceitando mais tempo:

```bash
python treinar_cnn.py --model-size medio --max-por-classe 700 --max-teste-por-classe 250 --epochs 20 --img-size 128
```

Rodar webcam com CNN:

```bash
python tradutor_libras_cnn_tempo_real.py --min-confidence 0.70 --suavizacao 5 --mostrar-crop
```

Arquivos gerados pelo treino CNN:

```text
modelo/libras_cnn.keras
modelo/labels_cnn.json
```

## Sequencia recomendada

Para usar o metodo mais estavel:

```bash
cd /Users/CharlieKuster/Documents/Unifesp/IA3/IA-libras
source venv/bin/activate
python treinar_modelo.py --max-por-classe 400 --augmentacoes-camera 2
python tradutor_libras_tempo_real.py --min-confidence 0.6 --suavizacao 5
```

Para testar a CNN:

```bash
cd /Users/CharlieKuster/Documents/Unifesp/IA3/IA-libras
source venv/bin/activate
python treinar_cnn.py
python tradutor_libras_cnn_tempo_real.py --min-confidence 0.70 --suavizacao 5 --mostrar-crop
```

## Gerar graficos comparativos

Depois de treinar KNN e CNN, gere os graficos para a discussao do relatorio:

```bash
python gerar_graficos_comparacao.py
```

Os arquivos serao salvos em:

```text
resultados_graficos/
```

Graficos gerados:

- comparacao de acuracia e erro;
- custo de entrada por amostra;
- amostras usadas por classe;
- qualidade da deteccao de mao no KNN;
- historico de treinamento da CNN;
- histograma de acuracia da CNN por epoca;
- tabela resumo comparando KNN e CNN.

## Problemas comuns

### A camera nao abre

Tente outro indice:

```bash
python tradutor_libras_tempo_real.py --camera 1
```

ou:

```bash
python tradutor_libras_cnn_tempo_real.py --camera 1
```

### A webcam erra letras parecidas

Tente aumentar a confianca minima e a suavizacao:

```bash
python tradutor_libras_tempo_real.py --min-confidence 0.7 --suavizacao 7
```

Para CNN:

```bash
python tradutor_libras_cnn_tempo_real.py --min-confidence 0.75 --suavizacao 7 --mostrar-crop
```

Tambem colete mais exemplos das letras confundidas.

### A CNN fica com acuracia baixa

Tente treinar com mais imagens e mais epocas:

```bash
python treinar_cnn.py --model-size medio --max-por-classe 700 --max-teste-por-classe 250 --epochs 20 --img-size 128
```

Se mesmo assim a validacao ficar perto de aleatoria, confira se as pastas `archive/train` e `archive/test` possuem os mesmos nomes de letras e se as imagens nao estao misturadas.
