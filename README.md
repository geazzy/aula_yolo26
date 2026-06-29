# YOLO26 Pose — Detecção em Tempo Real (Flask + OpenCV)

Projeto prático de **Inteligência Artificial** para alunos do **4º período de Ciência da Computação (BCC)**. O objetivo é demonstrar detecção de pose humana em tempo real usando a webcam, com o modelo **YOLO26n-pose** da Ultralytics.

## Objetivo

Construir uma aplicação web simples que:

1. Captura frames da webcam via OpenCV
2. Executa inferência de pose com YOLO26
3. Transmite o vídeo anotado para o navegador via streaming MJPEG (Flask)

O foco didático está em entender que **vídeo é uma sequência de matrizes (imagens)** processadas por uma rede neural, e em explorar os **keypoints COCO** do rosto (nariz e olhos).

## Pré-requisitos

- **Python 3.12+** instalado
- **[uv](https://docs.astral.sh/uv/)** — gerenciador de pacotes e ambientes (substitui `pip` + `venv`)
- **Webcam** funcional
- **Navegador** moderno (Chrome, Firefox, Edge)
- Conexão com a internet na **primeira execução** (download automático do modelo `yolo26n-pose.pt`)

## Instalação do uv

Se ainda não tiver o `uv` instalado, execute no terminal:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

Reinicie o terminal e confirme:

```bash
uv --version
```

Documentação oficial: https://docs.astral.sh/uv/getting-started/installation/

## Setup do projeto

Clone ou copie este repositório e, na pasta do projeto:

```bash
cd aula_yolo26
uv sync
```

> Se estiver criando o projeto do zero (como na aula), os comandos originais são:
>
> ```bash
> uv init --name aula-yolo26 --python 3.12
> uv add flask opencv-python ultralytics
> ```

O `uv` cria automaticamente o ambiente virtual em `.venv/` e gera o `uv.lock` para versões reproduzíveis em todas as máquinas da turma.

## Como executar

```bash
uv run python app.py
```

Abra no navegador: **http://localhost:5000**

Para encerrar o servidor, pressione `Ctrl+C` no terminal.

## Estrutura do código

```text
aula_yolo26/
├── app.py              # Backend Flask + inferência YOLO26
├── templates/
│   └── index.html      # Página web com stream de vídeo
├── pyproject.toml      # Dependências do projeto
├── uv.lock             # Lockfile reproduzível
└── README.md
```

### Fluxo principal (`generate_frames`)

A função `generate_frames()` em `app.py` é um **gerador Python** que:

1. Abre a webcam com `cv2.VideoCapture(0)`
2. Lê cada frame (matriz NumPy)
3. Passa o frame pelo modelo YOLO26 com `conf=0.5`
4. Anota o frame (Opção A: plot automático)
5. Codifica em JPEG e envia como chunk multipart para o navegador
6. Libera a câmera no `finally` ao encerrar

O navegador consome o stream na rota `/video_feed` através de uma tag `<img>` — não é WebRTC nem WebSocket, é **MJPEG over HTTP**.

## Opção A vs B

No arquivo `app.py`, há duas abordagens de visualização:

| | Opção A (ativa) | Opção B (comentada) |
|---|---|---|
| **Método** | `results[0].plot()` | Extração manual de `keypoints.xy` |
| **O que faz** | YOLO desenha esqueleto e bbox automaticamente | Você desenha círculos no nariz e olhos com OpenCV |
| **Didática** | Resultado rápido, "mágica da lib" | Conecta coordenadas (x, y) à álgebra linear |

Para demonstrar a Opção B ao vivo na aula:

1. Comente a linha da Opção A (`annotated_frame = results[0].plot()`)
2. Descomente o bloco da Opção B (remova as aspas triplas `'''`)

## Pulo do gato didático (COCO sem boca)

O modelo de pose do YOLO é treinado no dataset **COCO**, que define **17 keypoints** humanos:

| Índice | Ponto |
|--------|-------|
| 0 | Nariz |
| 1 | Olho esquerdo |
| 2 | Olho direito |
| 3–4 | Orelhas |
| 5–16 | Ombros, cotovelos, punhos, quadris, joelhos, tornozelos |

**O COCO não possui um keypoint para a boca.** Isso é uma excelente oportunidade para explicar que *uma IA só detecta o que foi rotulado no dataset de treinamento*. Para detectar a boca com precisão, seria necessário um modelo de *face landmarks* treinado em outro dataset.

## YOLO26 end-to-end

O **YOLO26** é a arquitetura mais recente da Ultralytics, otimizada para inferência em tempo real. Diferente de versões anteriores que dependiam fortemente de **Non-Maximum Suppression (NMS)** pós-processamento, o YOLO26 adota uma abordagem mais **end-to-end**, reduzindo a latência e simplificando o pipeline — ideal para aplicações ao vivo como esta.

Na prática, os alunos percebem a fluidez do stream sem precisar entender os detalhes internos da arquitetura, mas vale mencionar que a escolha do modelo (`yolo26n-pose`, variante **Nano**) prioriza velocidade sobre precisão máxima.

## Troubleshooting

### Webcam ocupada ou não encontrada

```
[ WARN:0] Can't open camera by index
```

- Feche outros programas que usam a câmera (Zoom, Teams, Cheese, etc.)
- Tente trocar o índice em `cv2.VideoCapture(0)` para `1` ou `2`
- No Linux, verifique permissões: `ls -l /dev/video*`

### Permissões no Linux

Se a webcam não abrir, adicione seu usuário ao grupo `video`:

```bash
sudo usermod -aG video $USER
```

Faça logout e login novamente.

### Primeiro download lento do modelo

Na primeira execução, o Ultralytics baixa automaticamente `yolo26n-pose.pt` (~6 MB). Isso pode levar alguns segundos dependendo da conexão. Execuções seguintes usam o cache local.

### Porta 5000 já em uso

```
Address already in use
```

Outro processo está usando a porta 5000. Encerre-o ou altere a porta em `app.run(port=5001)`.

### Erro de importação do PyTorch/CUDA

O `ultralytics` instala PyTorch como dependência. Em máquinas sem GPU NVIDIA, o PyTorch roda em CPU automaticamente — a inferência funciona, mas pode ser mais lenta. Isso é esperado para a aula.

### `uv: command not found`

Reinstale o uv conforme a seção [Instalação do uv](#instalação-do-uv) e reinicie o terminal.
