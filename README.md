# SF - Monitoramento Inteligente

## Visão geral do projeto

O projeto consiste em um sistema de visão computacional em tempo real, capaz de capturar vídeo e executar detecção de objetos/ pessoas com IA, utilizando o Strategy Design Pattern, permitindo que diferentes modelos de inteligência artificial possam ser utilizados.

## Instalação do Ambiente

1. Instalar Python  
   Após instalado, certifique-se de que a instalação foi bem sucedida:

```
python --version
```

2. Criar o ambiente virtual (venv)  
   Para evitar conflitos entre bibliotecas, utilizamos um ambiente virtual:

```
python -m venv venv
```

Isso criará uma pasta chamada:

```
venv/
```

3. Ativar o ambiente virtual  
   No terminal Windows execute:

```
venv\Scripts\activate
```

No terminal Linux execute:

```
source venv/bin/activate
```

Após ativar, o terminal ficará assim:

```
(venv) C:\Users\usuario\projeto>
```

4. Atualizar o pip  
   Recomendado atualizar o gerenciador de pacotes:

```
pip install --upgrade pip
```

5. Instalar bibliotecas necessárias  
   Atualmente, o projeto está utilizando as seguintes bibliotecas principais:

- OpenCV
- YOLO
- NumPy

Instale todas essas libs acima:

```
pip install opencv-python
pip install ultralytics
pip install numpy
```

5. Iniciar o projeto  
   Rode o projeto executando o comando abaixo:

```
python main.py
```
