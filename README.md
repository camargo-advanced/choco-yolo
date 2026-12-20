# Choco YOLO 🍫

Detector de chocolates em imagens e vídeo de webcam com YOLO11s e OpenCV.
O modelo local reconhece cinco variedades de chocolate. Você também pode treinar
o detector com outras classes usando um conjunto de imagens anotadas no formato YOLO.

## Instalação

Na raiz do projeto, com Python 3.10 ou superior e um terminal Bash, execute

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e .
choco --help
```

O repositório inclui 194 fotos sem dados de GPS e suas anotações em dataset/. Para detectar chocolates, forneça pesos treinados
de uma fonte confiável ou siga o treinamento abaixo. Para usar a webcam é preciso
ter uma câmera e uma sessão gráfica.

## Detectar chocolates

Coloque o modelo em `models/best.pt` ou passe o caminho com `--weights`.

```bash
choco predict caminho/da/foto.jpg
choco webcam --camera 0 --conf 0.35
```

A imagem anotada fica em `runs/predict*/`. Na webcam, pressione **Q** para sair.
A opção `--conf` define o limiar de confiança para exibir uma detecção.

## Treinar com o dataset incluído

```bash
choco prepare
choco train --epochs 60 --batch 8 --imgsz 640
```

## Usar outro dataset

Crie `data/data.zip` com os seguintes arquivos diretamente na raiz do ZIP.

```text
classes.txt
images/
  foto01.jpg
  foto02.jpg
labels/
  foto01.txt
  foto02.txt
```

Inclua pelo menos dez imagens JPG, JPEG ou PNG com nomes base únicos.
Liste uma classe por linha em `classes.txt`. Cada objeto ocupa uma linha no
TXT correspondente, com índice da classe a partir de zero e coordenadas
normalizadas na ordem `classe centro_x centro_y largura altura`.
Uma imagem sem objetos deve ter um TXT vazio.

```bash
choco prepare --archive data/data.zip --output data/custom
choco train --data data/custom/dataset.yaml
```

A preparação embaralha as imagens com semente 42, separa aproximadamente
80% para treino, 10% para validação e 10% para teste e gera
`data/dataset/dataset.yaml`. Para preservar os dados existentes, uma nova
divisão exige outro destino. Use `choco prepare --output data/v2` e depois
`choco train --data data/v2/dataset.yaml`.

O treino parte de `models/yolo11s.pt`. Se o arquivo estiver ausente, o
Ultralytics tenta baixar os pesos iniciais. Use o caminho impresso ao fim do treino
para avaliar o melhor modelo e gerar previsões. Exemplo para a primeira execução

```bash
choco evaluate --weights runs/train/weights/best.pt
choco predict data/dataset/test/images --weights runs/train/weights/best.pt
```

Consulte a evolução do treinamento em `runs/train*/results.png` e a matriz de
confusão e as curvas de avaliação em `runs/test*/`.

## Experimento local

As 194 fotos foram divididas em 155 para treino, 19 para validação e 20
para teste. As classes são 40% Leite Caju, 40% Pistache, 55% Leite Coco,
70% Cacau e Branco Berries.

| Modelo | Precisão | Recall | mAP50 | mAP50–95 |
| --- | ---: | ---: | ---: | ---: |
| best.pt local | 96,05% | 93,02% | 96,57% | 78,31% |

A avaliação usou Ultralytics 8.4.213 nas 20 imagens de teste. A amostra é
pequena e não foi possível confirmar se essas fotos ficaram fora do treinamento
do modelo recebido. Para medir generalização, reserve fotos de sessões de captura
independentes antes de treinar.

## Organização

- `choco_yolo/` contém os comandos, a preparação dos dados e a webcam.
- `tests/` contém testes que podem rodar sem câmera, GPU ou fotos reais.
- `.github/workflows/` executa os testes em pushes e pull requests.
- `data/`, `models/`, `runs/` e `local/` ficam fora do Git.

## Contribuições e licença

Veja [como contribuir](CONTRIBUTING.md). O código original deste projeto usa a
[licença MIT](LICENSE). As imagens e anotações não têm licença de reutilização definida. Os pesos não estão incluídos. As dependências têm
licenças próprias, incluindo a [AGPL-3.0 do Ultralytics](https://github.com/ultralytics/ultralytics/blob/main/LICENSE).
