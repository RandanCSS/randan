#!/usr/bin/env python
# coding: utf-8

'''
(EN) A module for formatting to a dataframe files of the formats: CSV, Excel and JSON. It facilitates working with data from social media
(RU) Модуль для оформления в датафрейм таблиц из файлов формата CSV, Excel и JSON в рамках работы с данными из социальных медиа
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
        # from google_drive_downloader import GoogleDriveDownloader
        from IPython.display import display
        from randan.tools import coLabAdaptor, os_wrapper, scrapingTools # модули для
            # (а) адаптации текущего скрипта к файловой системе CoLab
            # (б) упрощения работы с OS
            # (в) упрощения скрапинга

        import os, pandas, traceback, warnings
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

# Функции..
def excel2df(*arg):
    # print(*arg)
    fileName, folder, slash = getFolderFile(*arg)
    folderFile = folder + fileName
    # print(folderFile)
    error = None
    try:
        df = pandas.read_excel(folderFile, index_col=0)
        print(f'Файл "{folderFile}" импортирован')
    except:
        errorDescription = sys.exc_info()
        error = str(errorDescription[1]).replace("No module named '", '').replace("'", '').replace('_', '')
        print('error:', error)

    if error == None:
        display(df.head())
        print('Число столбцов:', df.shape[1], ', число строк', df.shape[0], '\n')
    else:
        df = None
    return df, error, fileName, folder, slash

def files2df(*arg):
    """
    Функция для оформления в датафрейм таблицы из файла формата Excel и присоединения к ней связанных ключом (id) таблиц из файлов форматов CSV, Excel и JSON, расположенных в той же директории

    Parameters
    ----------

    """
    # print(*arg)
    print('Эта функция предназначена для оформления в датафрейм таблицы из файла формата Excel'
          , 'и присоединения к ней связанных ключом (id) таблиц из файлов форматов CSV, Excel и JSON,'
          , 'расположенных в той же директории')
    df, error, fileName, folder, slash = excel2df(*arg)
    # print('fileName', fileName) # для отладки
    # print('folder', folder) # для отладки

    columnsWithId_df = scrapingTools.get_columnsWithId(df) # для выдач, содержащих столбец id, проверка дублирующихся строк по таким столбцам
    # print('Столбцы, по которым проверяю дублирующиеся записи:', columnsWithId_df) # для отладки

    if not error:
        if slash in fileName: # если директория содерджится в fileName; если так, то полный путь приоритетен перед folder
            folder = slash.join(fileName.split(slash)[:-1]) + slash # из полного пути убрать имя файла
            fileName = fileName.split(slash)[-1] # из полного пути оставить только имя файла
            folder = coLabAdaptor.folderCoLab_folderIn_comparison(folder) # если директория не подана явно, функция проверяет, не в CoLab ли происходит дело       

        fileNameS = os.listdir(folder)
        print('fileNameS:', fileNameS)
        # print('fileName:', fileName) # для отладки
        if fileName in fileNameS: fileNameS.remove(fileName)
    
        formatS = ['XLSX', 'CSV', 'JSON']
        for frmt in formatS:
            print(
f'''--- Если требуется найти ещё файл формата \033[1m{frmt}\033[0m для присоединения, то нажмите Enter
--- Если НЕ требуется, то нажмите пробел и затем Enter''')

            if len(input()) == 0:
                fileNamesForImport = []
                for fileName in fileNameS:
                    if ('.' + frmt.lower()) in fileName:
                        print(
f'''--- Найден файл \033[1m{fileName}\033[0m . Если он подходит, то нажмите Enter
--- Если искать дальше, то нажмите пробел и затем Enter''')

                        if len(input()) == 0:
                            fileNamesForImport.append(fileName)
                            print(
f'''--- Файл \033[1m{fileName}\033[0m учтён методом .merge('outer') ; если требуется найти ещё файл формата \033[1m{frmt}\033[0m , то нажмите Enter
--- Если НЕ требуется, то нажмите пробел и затем Enter''')

                            if len(input()) > 0:
                                break
    
                if len(fileNamesForImport) > 0:
                    # print('fileNamesForImport', fileNamesForImport) # для отладки
                    # print('folder', folder) # для отладки
                    # print('fileName', fileName) # для отладки

                    # error = None
                    try:
                        for fileName in fileNamesForImport:
                            if 'xlsx' in fileName: dfAdditional = pandas.read_excel(f'{folder}{fileName}', index_col=0)
                            if 'csv' in fileName: dfAdditional = pandas.read_excel(f'{folder}{fileName}', index_col=0)
                            if 'json' in fileName: dfAdditional = pandas.read_excel(f'{folder}{fileName}', index_col=0)

                            columnsWithId_dfAdditional = scrapingTools.get_columnsWithId(dfAdditional) # для выдач, содержащих столбец id, проверка дублирующихся строк по таким столбцам
                            # print('Столбцы, по которым проверяю дублирующиеся записи:', columnsWithId_dfAdditional) # для отладки

                            columnsWithId_common = list(set(columnsWithId_df) & set(columnsWithId_dfAdditional))
                            df = df.merge(dfAdditional, on=columnsWithId_common, how='outer')

                    except Exception as excptn:
                        error = f"{type(excptn).__name__}: {str(excptn).split('Stacktrace:')[0].strip()}"
                        print(error)
                        print(traceback.format_exc().split('Stacktrace:')[0].strip())

                else: print(f'Файлы форматов \033[1m{formatS}\033[0m не найдены в директории\n')

        if not error:
            display(df.head())
            print('Число столбцов:', df.shape[1], ', число строк', df.shape[0], '\n')

        else: df = None
    return df, error, folder

# .. импорта наиболее свежего файла (в т.ч. словаря эмитентов, в т.ч. с рейтингами)
def getFileUptodateName(fileNameMask, fileS_toDrop, path):
    # print("Работаю с fileNameMask:", fileNameMask) # для отладки
    if os.path.exists(path):
        # print(f"Путь '{path}' существует") # для отладки
        fileNameS_inDirectory = os.listdir(path)
        if fileS_toDrop:
            fileNameS_inDirectory = [fileName for fileName in fileNameS_inDirectory if fileName not in fileS_toDrop]
        fileNameS_inDirectory.sort(reverse=True)        
        for fileName in fileNameS_inDirectory:
            if fileNameMask in fileName:
                print("Найден файл с названием:", fileName) # для отладки
                return fileName
                break

        # fileUptodate = pandas.read_excel('Замеры рейтингов' + slash + fileName)
        # # display('fileUptodate:', fileUptodate) # для отладки

    else:
        print(f"Путь '{path}' НЕ существует, поэтому исполнение скрипта приостанавливается")
        print('Сейчас появится надпись: "An exception has occurred, use %tb to see the full traceback.\nSystemExit" -- так и должно быть')
        input()
        warnings.filterwarnings("ignore")
        sys.exit()

# .. импорта наиболее свежего файла (в т.ч. словаря эмитентов, в т.ч. с рейтингами)
def getFreshestFleName(fileNameMask, fileS_toDrop=None, folder=None):
    # print('fileNameMask:', fileNameMask) # для отладки

    folder = coLabAdaptor.folderCoLab_folderIn_comparison(folder) # если директория не подана явно, функция проверяет, не в CoLab ли происходит дело
    # print('folder:', folder) # для отладки

    if os.path.exists(folder):
        # print(folder, 'существует') # для отладки

        fileS_in_folder = os_wrapper.list_by_freshness( # список директорий и субдиректорий внутри folder , удовлетворяющих условиям и упорядоченных по "свежести"
            folder,
            filter_dirEntry=lambda e: (fileNameMask in e.name and e.is_file(follow_symlinks=False)))

        if fileS_in_folder:
            if fileS_toDrop:
                fileS_in_folder = [file for file in fileS_in_folder if file not in fileS_toDrop]
            
            if fileS_in_folder:
                print(f'Искомый файл найден: \033[1m{fileS_in_folder[0]}\033[0m') # для отладки
                return fileS_in_folder[0]

        print('Искомый файл не найден') # для отладки

    else: print(folder, 'не существует')

def getFolder():
    folder = input('--- С какой директорией хотите работать? Укажите полный путь к ней, включая её саму:')
    folder = folder.replace('"', '') # поскольку в Windows путь из Проводника закавычен
    slash = '\\' if os.name == 'nt' else '/' # выбор слэша в зависимости от ОС
    return folder, slash

def getFolderFile(*arg): # арки: fileName и folder
    # print(*arg)
    slash = '\\' if os.name == 'nt' else '/' # выбор слэша в зависимости от ОС
    if len(arg) == 0:
        # print(0)
        folderFile = input('--- С каким файлом хотите работать? Укажите полный путь, включая название файла:')
        folderFile = folderFile.replace('"', '') # поскольку в Windows путь из Проводника закавычен
        # print(folderFile)
        fileName = folderFile.split(slash)[-1]
        # print(fileName)
        folder = slash.join(folderFile.split(slash)[:-1]) # из полного пути убрать имя файла
        folder += slash
        # print(folder)

    if len(arg) == 1:
        # print(1)
        fileName = arg[0]
        fileName = fileName.replace('"', '') # поскольку в Windows путь из Проводника закавычен
        # print(fileName)
        folder = ''
        # print(folder)

    if len(arg) == 2:
        # print(2)
        fileName = arg[0]
        fileName = fileName.replace('"', '') # поскольку в Windows путь из Проводника закавычен
        # print(fileName)
        folder = arg[1]
        folder = folder.replace('"', '') # поскольку в Windows путь из Проводника закавычен
        folder += slash
        # print(folder)
    return fileName, folder, slash

# def googleDriver2local(file_id, dest_path):
#     GoogleDriveDownloader.download_file_from_google_drive(file_id=file_id, dest_path=dest_path)
#     error = None
#     try:
#         df = pandas.read_excel(dest_path, index_col=0)
#     except:
#         errorDescription = sys.exc_info()
#         error = str(errorDescription[1]).replace("No module named '", '').replace("'", '').replace('_', '')
#         print('error:', error)

#     if error == None:
#         display(df.head())
#         print('Число столбцов:', df.shape[1], ', число строк', df.shape[0], '\n')
#     else:
#         df = None
#     return df, error
