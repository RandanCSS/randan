#!/usr/bin/env python
# coding: utf-8

'''
(EN) A module for exporting a dataframe to a file of one of the formats: CSV, Excel and JSON
(RU) Модуль для экспорта датафрейма в файл одного из флорматов: CSV, Excel и JSON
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
        from randan.tools import coLabAdaptor, textPreprocessor, varPreprocessor # модули для
            # (а) адаптации текущего скрипта к файловой системе CoLab
            # (б) предобработки неформализованного текста
            # (в) предобработки переменных номинального, порядкового, интервального и более высокого типа шкалы

        import os, pandas, traceback, xlsxwriter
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

def df2file(df_in, *arg, silentMode=False): # арки: fileName и folder
    df = df_in.copy()
    slash = '\\' if os.name == 'nt' else '/' # выбор слэша в зависимости от ОС

# ********** Выяснить поданные аргументы
    if len(arg) == 0:
        # print('len(arg) == 0')
        fileName = ''
        folder = ''

    elif len(arg) == 1:
        # print('len(arg) == 1')
        fileName = arg[0]
        folder = ''

    elif len(arg) == 2:
        # print('len(arg) == 2')
        fileName = arg[0]
        folder = arg[1]

    # print('fileName:', fileName) # для отладки        
    # print('folder:', folder) # для отладки

    if not silentMode and not fileName: fileName = input('--- Впишите имя сохраняемого файла (с расширением) и нажмите Enter:')
    elif silentMode and not fileName:
        print('--- Вы не подали имя сохраняемого файла (с расширением)')
        return None

    if not silentMode and folder: print(f'Сохраняю файл \033[1m{fileName}\033[0m в директорию \033[1m{folder}\033[0m')
    elif slash in fileName: # если директория содерджится в fileName; если так, то полный путь приоритетен перед folder
        # print('fileName:', fileName) # для отладки        

        folder = slash.join(fileName.split(slash)[:-1])
        # print('folder:', folder) # для отладки

        fileName = fileName.split(slash)[-1]
        # print('fileName:', fileName) # для отладки        

    elif not silentMode: folder = input('--- Впишите директорию, в которую сохранить файл (если имя файла уже содержит путь к нему, то не вписывайте ничего) и нажмите Enter:')

    folder = coLabAdaptor.folderCoLab_folderIn_comparison(folder) # если директория не подана явно, функция проверяет, не в CoLab ли происходит дело
    # if folder and not folder.endswith(('\\', '/')): folder += slash

    if not silentMode: print(f'Сохраняю файл \033[1m{fileName}\033[0m в директорию \033[1m{folder}\033[0m')

# ********** Выяснить расширение сохраняемого файла
    # print('Имя сохраняемого файла:', fileName)
    fileFormatChoice = fileName.rsplit('.', 1)[-1]
    if fileFormatChoice and (fileFormatChoice not in ['csv', 'json', 'xlsx']):
        print("--- Вы подали название сохраняемого файл c недопустимым расширением (допустимы: 'csv', 'json', 'xlsx')")
        return None
        
    elif not fileFormatChoice:
        if not silentMode:
            while True:
                print('--- Если хотите сохранить датафрейм в файл Excel, нажмите Enter;'
                      , '\n--- если же хотите в файл формата CSV или JSON, впишите букву "c" или "j" соответственно и нажмите Enter')

                fileFormatChoice = input()
                # print(folder + fileName.capitalize() + fileFormatChoice)
                if len(fileFormatChoice) == 0:
                    fileFormatChoice = 'xlsx'
                    break

                elif fileFormatChoice == 'c':
                    fileFormatChoice = 'csv'
                    break
    
                elif fileFormatChoice == 'j':
                    fileFormatChoice = 'json'
                    break

                else: print('--- Вы ввели что-то не то; попробуйте, пожалуйста, ещё раз..')

        else:
            print("--- Вы не подали расширение в названии сохраняемого файла (допустимы: 'csv', 'json', 'xlsx')")
            return None

        fileName += '.' + fileFormatChoice

# ********** В зависимости от расширения сохраняемого файла выполнить сохранение
    # print('Расширение файла:', fileFormatChoice)
    # print('folder:', folder) # для отладки
    # print('fileName:', fileName) # для отладки
    if fileFormatChoice == 'xlsx':
        textColS = df.select_dtypes(include=['object', 'string']).columns
        for column in textColS: df[column] = df[column].apply(textPreprocessor.dropControlCharacters)
            # ^ чистка текстов от control characters (недопустимых при экспорте в файлы формата типа Excel)

        try:
            df.to_excel(folder + fileName, engine='xlsxwriter', index=False)
            # print(folder + fileName)

        except (Exception, KeyboardInterrupt) as excptn: # обработать прерывания по воле пользователя или ошибок
            print(f"{type(excptn).__name__}: {str(excptn).split('Stacktrace:')[0].strip()}") # для отладки
            print(traceback.format_exc().split('Stacktrace:')[0].strip()) # показ точной строчки кода с ошибкой

    if fileFormatChoice == 'csv':
        textColS = df.select_dtypes(include=['object', 'string']).columns
        for column in textColS: df[column] = df[column].apply(textPreprocessor.dropControlCharacters)
            # чистка текстов от control characters (недопустимых при экспорте в файлы формата типа Excel)

        df.to_csv(folder + fileName, encoding='utf-8-sig', index=False)

    if fileFormatChoice == 'json': df.to_json(folder + fileName, force_ascii=False, indent=4, orient='records')
    return None

def df2fileShell(complicatedNamePart, df, fileFormatChoice, folder, method, momentCurrent, silentMode=False):
    if not complicatedNamePart: complicatedNamePart = ''
    columnsToJSON = varPreprocessor.jsonChecker(df) # проверка всех столбцов на наличие в их ячейках JSON-формата
    folder = coLabAdaptor.folderCoLab_folderIn_comparison(folder) # если директория не подана явно, функция проверяет, не в CoLab ли происходит дело
    # print('complicatedNamePart:', complicatedNamePart) # для отладки        
    # print('fileName:', f"{momentCurrent.strftime('%Y%m%d')}{complicatedNamePart}{method}.{fileFormatChoice}") # для отладки        
    # print('folder:', folder) # для отладки

    if len(columnsToJSON) > 0:
        if not silentMode: print(f"В выгрузке{' метода ' + method if method else ''} есть столбцы, содержащие внутри своих ячеек JSON-объекты; Excel не поддерживает JSON-формат;",
                                 'чтобы формат JSON не потерялся, сохраняю эти столбцы в файл формата НЕ XLSX, а JSON. Остальные же столбцы сохраняю в файл формата XLSX')

        columnsToJSON.append('id')
        if 'from_id' in df.columns: columnsToJSON.append('from_id')
        if 'owner_id' in df.columns: columnsToJSON.append('owner_id')

        # print('columnsToJSON:', columnsToJSON) # для отладки
        df2file(df[columnsToJSON], folder + f"{momentCurrent.strftime('%Y%m%d')}{complicatedNamePart}{'_' + method if method else ''}_JSON_varS.json", silentMode=silentMode)
        columnsToJSON.remove('id')
        if 'from_id' in columnsToJSON: columnsToJSON.remove('from_id')
        if 'owner_id' in columnsToJSON: columnsToJSON.remove('owner_id')
        df2file(df.drop(columnsToJSON, axis=1), folder + f"{momentCurrent.strftime('%Y%m%d')}{complicatedNamePart}{'_' + method if method else ''}_Other_varS.{fileFormatChoice}", silentMode=silentMode)
    else: df2file(df, folder + f"{momentCurrent.strftime('%Y%m%d')}{complicatedNamePart}{'_' + method if method else ''}.{fileFormatChoice}", silentMode=silentMode)
