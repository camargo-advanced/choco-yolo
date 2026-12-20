# Como contribuir

Para relatar um erro, inclua o comando, o resultado esperado, a mensagem de erro
e as versões do Python e do Ultralytics. Remova caminhos pessoais dos registros.

Para propor uma mudança, crie uma branch e inclua um teste que reproduza o
comportamento. Depois de instalar o projeto conforme o README, execute

```bash
python -m unittest discover -v
choco --help
git diff --check
```

No pull request, descreva a mudança e como a verificou. Para alterações no
modelo, informe a divisão dos dados, a semente e os parâmetros de treinamento.
Use dados sintéticos nos testes. Mantenha fotos pessoais, pesos e saídas de treino fora do Git.
