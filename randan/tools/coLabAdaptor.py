#!/usr/bin/env python
# coding: utf-8

'''
(EN) A module for adapting the current script to the CoLab file system
(RU) Модуль для адаптации текущего скрипта к файловой системе CoLab
'''

# Активировать требуемые для работы скрипта модули и пакеты + пререквизиты
# В общем случае требуются следующие модули и пакеты (запасной код, т.к. они прописаны в setup)
# subprocess & sys -- эти пакеты обычно предустановлены. Если с ними какая-то проблема, то из этого скрипта решить их сложно
from subprocess import check_call, CalledProcessError
import sys

# --- остальные модули и пакеты
MAX_ATTEMPTS = 3
attempt = 1

while True:
    try:
        from randan.tools import colorizer # модуль для раскрашивания вывода на экран
        import os
        break # выход из цикла while True

    except (ImportError, ModuleNotFoundError) as excptn_1:
        module = (excptn_1.name or '').split('.')[0]
        if attempt > MAX_ATTEMPTS:
            print(
f'Пакет {module} НЕ удалось импортировать за {MAX_ATTEMPTS} попытки; он требуется для работы скрипта, поэтому попробуйте инсталлировать его вручную, после чего снова запустите скрипт')

            raise

        print(
f'Пакет {module} НЕ прединсталлирован, но он требуется для работы скрипта, поэтому будет инсталлирован сейчас. Попытка № {attempt} из {MAX_ATTEMPTS}')

        try: check_call([sys.executable, '-m', 'pip', 'install', module, '--quiet', '--disable-pip-version-check'])
        except CalledProcessError as excptn_2:
            print(f"Не удалось установить {module}. {type(excptn_2).__name__}: {str(excptn_2).split('Stacktrace:')[0].strip()}")
            raise

        attempt += 1
    
@colorizer.gray_prints
def coLabAdaptor(silentMode=False):
    MAX_ATTEMPTS = 3
    folderCoLab = None
    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            from google.colab import drive
            drive.mount('/content/drive')
            folderCoLab = '/content/drive/MyDrive/Colab Notebooks'
            if not silentMode: print('Похоже, я исполняюсь в CoLab, поэтому сейчас появится окно с просьбой открыть доступ для сохранения результатов работы на Ваш Google Drive\n')
            break

        except ModuleNotFoundError:
            if not silentMode and attempt == MAX_ATTEMPTS: print('Похоже, я исполняюсь не в CoLab\n')

    return folderCoLab

@colorizer.gray_prints
def folderCoLab_folderIn_comparison(folder=None, silentMode=False): # если директория не подана явно, функция проверяет, не в CoLab ли происходит дело
    if not folder:
        folderCoLab = coLabAdaptor(silentMode=silentMode) # либо '/content/drive/MyDrive/Colab Notebooks' , либо None
        if folderCoLab: folder = folderCoLab
        else: folder = os.getcwd()

    slash = '\\' if os.name == 'nt' else '/' # выбор слэша в зависимости от ОС
    if folder and not folder.endswith(slash):folder += slash
    # print('folder:', folder) # для отладки

    return folder
