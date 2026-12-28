# Simplificando Complexidades: códigos dos livros

Códigos dos livros da série **Simplificando Complexidades**, de Anthony Lins. Cada arquivo traz, no início, o capítulo e a seção do livro de onde saiu e, no fim (ou nos comentários ao lado de cada `print`), a saída que aparece no livro. Assim você roda, compara e sabe que chegou ao mesmo resultado.

| Livro | Pasta |
|---|---|
| *Estatística sem medo* | [estatistica-sem-medo](estatistica-sem-medo) |
| *Matemática da IA sem medo* | [matematica-da-ia-sem-medo](matematica-da-ia-sem-medo) |

Os próximos livros da série entram aqui quando forem lançados.

## Como rodar

**No Google Colab (sem instalar nada):** abra [colab.research.google.com](https://colab.research.google.com), crie um notebook, cole o código do arquivo numa célula e rode. As bibliotecas usadas já vêm instaladas no Colab.

**No seu computador:** instale o Python 3 (3.11 ou mais novo) e, num terminal, dentro da pasta do livro:

```bash
python -m venv .venv
source .venv/bin/activate        # no Windows: .venv\Scripts\activate
pip install -r requirements.txt
python cap11_mao_na_massa/11_1_estatistica_descritiva_com_pandas.py
```

Com versões diferentes das bibliotecas, a última casa decimal de alguma saída pode mudar. O raciocínio e as conclusões continuam os mesmos.

## Errata, dúvidas e sugestões

A errata dos livros fica em [simplificandocomplexidades.com.br](https://simplificandocomplexidades.com.br). Achou um problema num código? Abra uma *issue* aqui no GitHub ou escreva para o e-mail que está na página de créditos do livro.

## Licença

Os **códigos** deste repositório estão sob a [licença MIT](LICENSE): você pode usar, copiar e adaptar em seus projetos e aulas, mantendo o aviso de autoria. Os **textos e figuras dos livros** não fazem parte desta licença e continuam com todos os direitos reservados.
