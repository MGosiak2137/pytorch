# Projekt PyTorch — eksperymenty do oddania

## Co zostało dodane

Projekt został rozbudowany tak, aby spełnić wymagania:

1. Porównanie, co zmienia dokładność modelu.
2. Model z pretrainingiem: `densenet_pretrained`.
3. Prostszy model z mniejszą liczbą warstw napisany ręcznie: `simple_cnn`.
4. Small ViT z pretrainingiem: `vit_small` na bazie `timm`.
5. Augmentacja danych treningowych.
6. Test na zbiorze SVHN.

## Jak uruchomić

```bash
pip install -r requirements.txt
python main.py
```

## Najważniejsze pliki

- `data.py` — ładowanie CIFAR10, CIFAR100 i SVHN oraz augmentacja.
- `model.py` — modele: DenseNet bez pretrainingu, DenseNet z pretrainingiem, prosty CNN, small ViT.
- `main.py` — trening, testowanie, lista eksperymentów i zapis wyników do `results.csv`.

## Co wpływa na dokładność

Na dokładność modelu wpływają głównie: architektura sieci, liczba warstw, pretraining, augmentacja danych, liczba epok, learning rate, batch size, optimizer oraz podobieństwo zbioru treningowego i testowego.

Pretraining zwykle poprawia wynik, ponieważ model zaczyna trening z wagami nauczonymi wcześniej na dużym zbiorze obrazów. Augmentacja może poprawić generalizację, ponieważ model widzi zmodyfikowane wersje obrazów i mniej zapamiętuje konkretne próbki treningowe. Mniejsza liczba warstw przyspiesza trening, ale może ograniczyć zdolność modelu do rozpoznawania bardziej złożonych cech.

## Uwaga praktyczna

W `main.py` ustawiono:

```python
TRAIN_SUBSET = 10000
TEST_SUBSET = 5000
EPOCHS = 5
```

To przyspiesza testowanie. Dla pełnego eksperymentu można ustawić:

```python
TRAIN_SUBSET = None
TEST_SUBSET = None
EPOCHS = 10
```
