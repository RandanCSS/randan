#!/usr/bin/env python
# coding: utf-8

'''
(EN) A module that simplifies and maximizes VK content extraction using the platform's official API method wall.getComments
(RU) Модуль для упрощения выгрузки контента ВК методом его API wall.getComments и максимизации размера этой выгрузки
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
        from datetime import datetime
        from randan.scrapingVK import scrapingVK_tools # модуль для упрощения скрапинга VK

        from randan.tools import calendarWithinYear, coLabAdaptor, df2file, os_wrapper, scrapingTools # модули для
            # (а) работы с календарём конкретного года
            # (б) адаптации текущего скрипта к файловой системе CoLab
            # (в) сохранения датафрейма в файл одного из форматов: CSV, Excel и JSON в рамках работы с данными из социальных медиа
            # (г) упрощения работы с OS
            # (д) упрощения скрапинга

        import json, os, pandas, shutil, requests, time, traceback, warnings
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

# 1. Вспомогательные функции..
# .. обработки выдачи, помогающая работе с ключами
def dfsProcessor(complicatedNamePart,
                 folder,
                 df_additional,
                 df_in,
                 fields,
                 fileFormatChoice,
                 goS, # единственная из функций, принимающая этот аргумент
                 method,
                 momentCurrent,
                 offset,
                 owner_id,
                 params_extra,
                 post_id,
                 silentMode):

    df = pandas.concat([df_in, df_additional]) # порядок аргументов гарантирует, что в дальнейшем при keep='last' выживают именно новые записи

    columnsWithId = scrapingTools.get_columnsWithId(df) # для выдач, содержащих столбец id, проверка дублирующихся строк по таким столбцам
    # print('Столбцы, по которым проверяю дублирующиеся записи:', columnsWithId) # для отладки

    if columnsWithId: df = df.drop_duplicates(columnsWithId, keep='last').reset_index(drop=True)
        # при дублировании записей из itemS из Temporal и от пользователя и новых записей, оставить новые

# Сохранение следа исполнения скрипта, прерванного пользователем или натолкнувшегося на ошибку
    if not goS:
        folder = coLabAdaptor.folderCoLab_folderIn_comparison(folder, silentMode)
        slash = '\\' if os.name == 'nt' else '/' # выбор слэша в зависимости от ОС
        temporal_exportPath = folder + f"{momentCurrent.strftime('%Y%m%d')}{complicatedNamePart}_Temporal" # folderCoLab_folderIn_comparison гарантирует завершающий слэш
        if not silentMode: print(f"Поскольку исполнение скрипта натолкнулось на ошибку или принудительно прервано, сохраняю выгруженный контент и текущий этап поиска в директорию '{temporal_exportPath}'")
        # print('temporal_exportPath:', temporal_exportPath) # для отладки
        if not os.path.exists(temporal_exportPath):
            os.makedirs(temporal_exportPath)
            if not silentMode: print(f"Директория '{temporal_exportPath}' создана")
        # else: print(f"Директория '{temporal_exportPath}' существует")

    # Сохранение следа исполнения скрипта, натолкнувшегося на ошибку, непосредственно в директорию Temporal в текущей директории

        scrapingTools.containerExport(temporal_exportPath + slash + 'comment_id.txt', comment_id if comment_id else '')

        if not fields: fields = []
        with open(temporal_exportPath + slash + 'fields.json', 'w', encoding='utf-8') as file:
            json.dump(fields, file, ensure_ascii=False, indent=4)

        scrapingTools.containerExport(temporal_exportPath + slash + 'method.txt', method)
        scrapingTools.containerExport(temporal_exportPath + slash + 'offset.txt', offset)
        scrapingTools.containerExport(temporal_exportPath + slash + 'owner_id.txt', owner_id if owner_id else '')

        with open(temporal_exportPath + slash + 'params_extra.json', 'w', encoding='utf-8') as file:
            json.dump(params_extra, file, ensure_ascii=False, indent=4)

        scrapingTools.containerExport(temporal_exportPath + slash + 'post_id.txt', post_id if post_id else '')

        df2file.df2fileShell(complicatedNamePart=f'{complicatedNamePart}_Temporal',
                             df=df,
                             fileFormatChoice=fileFormatChoice,
                             folder=temporal_exportPath,
                             method=method.split('.')[0] + method.split('.')[1][:1].upper() + method.split('.')[1][1:] if '.' in method else method, # чтобы избавиться от лишней точки в имени файла
                             momentCurrent=momentCurrent,
                             silentMode=silentMode)

        if not silentMode:
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                print(
'''Сейчас появится надпись: 'An exception has occurred, use %tb to see the full traceback.\nSystemExit' -- так и должно быть.
Модуль создан при финансовой поддержке Российского научного фонда по гранту 22-28-20473''')

                sys.exit()
    return df

# .. метода getComments из API ВК, помогающая работе с ключами
def wallGetCommentsCore(api_keyS,
                        comment_id,
                        count,
                        fields,
                        iteration,
                        keyOrder,
                        offset,
                        owner_id,
                        params_extra,
                        pause,
                        post_id,
                        silentMode,
                        version_api):
    '''
    Parameters
    ----------
    params_extra : dict -- только заполняет пустые аргументы, а не переопределяет
    '''

    df_additional = pandas.DataFrame()
    goS = True

    params_basic = {'access_token': api_keyS[keyOrder], # обязательный параметр
                    'comment_id': comment_id, # опциональный параметр, если требуется тред комментария
                    'count': count, # опциональный параметр
                    'extended': 1, # опциональный параметр, принудительно подаётся как 1 , потому что от этого никакой дополнительной не происходит
                    'fields': fields, # опциональный параметр
                    'need_likes': 1, # опциональный параметр, принудительно подаётся как 1 , потому что от этого никакой дополнительной не происходит
                    'offset': offset, # опциональный параметр
                    'owner_id': owner_id, # опциональный параметр, но без него не будет результата
                    'post_id': post_id, # опциональный параметр, но без него не будет результата
                    'v': version_api} # обязательный параметр

    PARAMS_PROTECTED = {'access_token', 'v'}
    if params_extra:
        for key, value in params_extra.items():
            if key in PARAMS_PROTECTED: continue
            if key not in params_basic or params_basic[key] is None: params_basic[key] = value

    params = {key: value for key, value in params_basic.items() if value not in (None, '', [])}

    for key, value in list(params.items()):
        if isinstance(value, (list, tuple)): # requests сериализует list как повторяющийся ключ, например: fields=a&fields=b , а wall.get ожидает fields=a,b
            params[key] = ','.join(map(str, value)) # склеить список в строку только для запроса; исходный fields остаётся нетронутым для dfColumnsProcessor

    goC = True
    tryer = 0
    while goC:
        response = requests.get('https://api.vk.ru/method/wall.getComments', params=params).json()
        # print('response', response) # для отладки
        if 'response' in response.keys():
            response = response['response']
            # print('    response.keys() внутри wallgetCommentsCore', response.keys()) # для отладки

            df_additional = pandas.json_normalize(response['items'])

            if not silentMode: print('    Итерация №', iteration, ', number of items', len(response['items']), '                                        ', end='\r')
                # ^ для визуализации процесса

            iteration += 1
            if len(df_additional) > 0: df_additional = scrapingVK_tools.dfColumnsProcessor(df_additional, fields, response, message='У комментариев к постам нет своего публичного URL')
            break # нет смысла в новых итерациях цикла while goC

        else:
            goC, goS, keyOrder, pause, response, tryer = scrapingVK_tools.errorProcessor(api_keyS, keyOrder, pause, response, tryer)
            params['access_token'] = api_keyS[keyOrder]            

    return df_additional, goS, iteration, keyOrder, pause, response

# 2. Основная функция
def wallGetComments(access_token=None,
                    comment_id=None,
                    count=None,
                    fields=None,
                    folder=None,
                    offset=None,
                    owner_id=None,
                    params=None,
                    post_id=None,
                    returnDfs=False,
                    silentMode=False,
                    version_api=None):
    '''
    Функция для выгрузки комментариев к постам ВК методом его API wall.getComments . Причём количество выгружаемых постов максимизируется посредством offset

    Parameters
    ----------
    Аргументы этой функции аналогичны аргументам метода https://dev.vk.com/ru/method/wall.getComments , за исключением аргументов folder , params , returnDfs и silentMode
    Причём они могут быть поданы и в качестве самостоятельных аргументов функции, и в качестве словаря params , который обычно подаётся в метод get пакета requests
    access_token : str
      comment_id : str -- опциональный аргумент, если требуется тред комментария
           count : int
          fields : list
          folder : str -- директория, в которой пользователь желает расположить выгружаемые данные и настройки выгрузки; по умолчанию, они расположатся в той же директории, в которой исполняется этот скрипт
          offset : int
        owner_id : str -- если пользователь не передат никакой owner_id , то в итоге подставляется owner_id разработчика: 80054288
          params : dict -- в случае наличия готового словаря с аргументами метода https://dev.vk.com/ru/method/wall.get , чтобы не подавать эти аргументы по отдельности; при этом приоритетен аргумент функции над ключом словаря params
         post_id : str -- если пользователь не передат никакой post_id , то в итоге подставляется post_id : 1
       returnDfs : bool -- в случае True функция возвращает итоговый датафрейм с постами и их метаданными; если исполнение функции прерывается пользователем или ошибкой, промежуточный датафрейм не возвращается и, независимо от значения returnDfs, сохраняется в директорию Temporal
      silentMode : bool -- в случае True в функции отключаются CLI-диалоги; при silentMode=False функция завершается через sys.exit()
     version_api : str
    '''

# 2.0 Настройки и авторизация
# 2.0.0 Некоторые базовые настройки запроса к API ВК
    fileFormatChoice = 'xlsx' # базовый формат сохраняемых файлов; формат json добавляется опционально через наличие columnsToJSON
    folder_file = None
    folder = coLabAdaptor.folderCoLab_folderIn_comparison(folder, silentMode)
    subfolder_in_folder = None
    folderWithTemporal = None
    goS = True
    itemS = pandas.DataFrame()
    itemS_additional = pandas.DataFrame() # на случай, если сигнал прерывания поступит до dfsProcessor
    keyOrder = 0
    method = 'wall.getComments'
    params_extra = {}
    slash = '\\' if os.name == 'nt' else '/' # выбор слэша в зависимости от ОС

    momentCurrent = datetime.now() # запрос текущего момента
    if not silentMode:
        print('\nТекущий момент:', momentCurrent.strftime('%Y%m%d_%H%M'), '-- он будет использован для формирования имён создаваемых директорий и файлов (во избежание путаницы в директориях и файлах при повторных запусках)\n')

    if silentMode: decision = '' # для веток, в которых silentMode у пользователя "не спрашивают"

# 2.0.1 Поиск следов прошлых запусков: ключей и данных; в случае их отсутствия -- получение настроек и (опционально) данных от пользователя
    api_keyS = scrapingTools.credentialsProcessor(access_token, 'VK', folder, 'https://docs.google.com/document/d/15RpdkHe8C91AqD4IBE7PLr-naMfA56a_vFeMQQx8NY8', os.listdir(folder), silentMode)

# Скрипт может начаться с данных, сохранённых при прошлом исполнении скрипта, прерванном пользователем или ошибкой
    # Поиск данных
    if not silentMode: print('Проверяю наличие директории Temporal с данными и их мета-данными, гипотетически сохранёнными при прошлом запуске скрипта, натолкнувшемся на ошибку')
    subfolderS_in_folder = os_wrapper.list_by_freshness( # список директорий и субдиректорий внутри folder , удовлетворяющих условиям и упорядоченных по "свежести"
        folder,
        filter_dirEntry=lambda e: (                                   # предикат по DirEntry
            e.name.endswith('Temporal') and 'VK' in e.name and        # дешёвые строковые проверки
            e.is_dir(follow_symlinks=False)                           # тип проверяем последним: это уже сискол (кешируется в DirEntry)
        ))

    for subfolder_in_folder in subfolderS_in_folder:
        if len(os.listdir(subfolder_in_folder)) < 7:
            if not silentMode: print(
f"В директории '{subfolder_in_folder}' есть директория, похожая на искомую Temporal , но в ней не 7-8 файлов (включая method.txt) => если это она, то либо повреждена, либо создалась при безрезультатном запуске; тогда Вам следует удалить её вручную") # допустимо 6 или 7 файлов

        else:
            comment_idTemporal = scrapingTools.containerImport(subfolder_in_folder + slash + 'comment_id.txt', str)
            with open(f'{subfolder_in_folder}{slash}fields.json', 'r', encoding='utf-8') as file: fieldsTemporal = json.load(file)
            offsetTemporal = scrapingTools.containerImport(subfolder_in_folder + slash + 'offset.txt', int)
            owner_idTemporal = scrapingTools.containerImport(subfolder_in_folder + slash + 'owner_id.txt', str)
            with open(f'{subfolder_in_folder}{slash}params_extra.json', 'r', encoding='utf-8') as file: params_extraTemporal = json.load(file)
            post_idTemporal = scrapingTools.containerImport(subfolder_in_folder + slash + 'post_id.txt', str)
            temporalNameS = os.listdir(subfolder_in_folder)
            folderWithTemporal, goC, itemS = scrapingTools.get_itemsTemporal(slash, subfolder_in_folder, temporalNameS) # goC -- сигнал выйти из for subfolder_in_folder in subfolderS_in_folder при успешном импорте itemS

            if not goC: # при успешном get_itemsTemporal goC = False
                if not silentMode:
                    print(f"Нашёл директорию '{subfolder_in_folder}'. В этой директории следующие промежуточные результаты одного из прошлых запусков скрипта:"
                          , '\n- скрипт остановился на offset', offsetTemporal)

                    print(f"- пользователь определил ID комментария: '{comment_id}'" if comment_idTemporal else '- пользователь НЕ определил ID комментария')
                    print(f"- пользователь определил поля: '{fieldsTemporal}'" if fieldsTemporal else '- пользователь НЕ определил поля')
                    print(f"- пользователь определил ID страницы: '{owner_id}'" if owner_idTemporal else '- пользователь НЕ определил ID страницы')
                    print(f"- пользователь определил ID поста: '{post_id}'" if post_idTemporal else '- пользователь НЕ определил ID поста')
                    print(f"- пользователь подал дополнительные настройки посредством словаря params: '{params_extraTemporal}'" if params_extraTemporal else '')

                    print(
f'''В дальнейшей работе могу опираться на эти промежуточные результаты. При этом случае ПРОТИВОРЕЧИЯ между найденными в директории '{subfolder_in_folder}'и поданными Вами при текущем запуске аргументами будут применены ПЕРВЫЕ.
--- Если следует опираться на промежуточные результаты, нажмите Enter;  
--- Если эти промежуточные результаты уже не актуальны и хотите, чтобы я удалил их, введите 'R' и нажмите Enter
--- Если хотите найти другие промежуточные результаты, нажмите пробел и затем Enter''')

                    try: decision = input()
                    except EOFError:
                        print('Похоже, исполняюсь неинтерактивной среде (например, CI или cron), поэтому включаю silentMode')
                        decision = ''
                        silentMode = True

                if not silentMode and decision.lower().strip() == 'r':
                    shutil.rmtree(subfolder_in_folder, ignore_errors=True)
                    goC = True # отмена сигнала выйти из for subfolder_in_folder in subfolderS_in_folder 
                    itemS = None # отмена

                    print(
f"Директорию '{subfolder_in_folder}' удалил, продолжаю поиск ещё одной директории Temporal с данными и их мета-данными, гипотетически сохранёнными при прошлом запуске скрипта, натолкнувшемся на ошибку")

                elif not silentMode and decision and decision.lower().strip() != 'r':
                    print(
f"Директорию '{subfolder_in_folder}' пропустил, продолжаю поиск ещё одной директории Temporal с данными и их мета-данными, гипотетически сохранёнными при прошлом запуске скрипта, натолкнувшемся на ошибку")

                    goC = True # отмена сигнала выйти из for subfolder_in_folder in subfolderS_in_folder 
                    itemS = None # отмена

                elif silentMode or not decision: # при silentMode Temporal-значения результаты принудительно берутся из свежей Temporal-директории и обретают статус постоянных и будут использоваться при исполнении скрипта
                    # ^ они обретают статус постоянных и при пустом decision

                    comment_id = comment_idTemporal
                    fields = fieldsTemporal
                    offset = offsetTemporal
                    owner_id = owner_idTemporal
                    params_extra = params_extraTemporal
                    post_id = post_idTemporal

                if not goC: break # выход из for subfolder_in_folder in subfolderS_in_folder при успешном импорте itemS

    if not silentMode and not folderWithTemporal: # если itemsTemporal, в т.ч. пустой, не существует и, следовательно, не существуют данные, сохранённые при прошлом запуске скрипта, натолкнувшемся на ошибку
        print('Не найдены (потому что их нет или они сознательно пропущены пользователем) подходящие данные, гипотетически сохранённые при прошлом запуске скрипта')

        # Если такие данные, сохранённые при прошлом запуске скрипта, не найдены, возможно, пользователь хочет подать свои данные для их дополнения
        folder, folder_file, itemS = scrapingTools.call_for_user_items(f'в котором есть ранее выгруженные из ВК методом {method} данные')
            # ^ теперь определены объекты: folder и folder_file (оба None или пользовательские), itemS (пустой или с прошлого запуска, или пользовательский)

    if not params and not access_token and not comment_id and not count and not fields and offset is None and not owner_id and not post_id and not returnDfs:
        # print('Пользователь не подал аргументы') # для отладки
        experiencedMode = False

    else:
        # print('Пользователь подал аргументы') # для отладки
        KEYS_BASIC = {'access_token', 'comment_id', 'count', 'extended', 'fields', 'need_likes', 'offset', 'owner_id', 'post_id', 'v'}
        experiencedMode = True
        if params:
            access_token = scrapingTools.argument_key_comparison(access_token, 'access_token', params)
            # print('access_token:', access_token) # для отладки

            comment_id = scrapingTools.argument_key_comparison(comment_id, 'comment_id', params)
            # print('comment_id:', comment_id) # для отладки

            count = scrapingTools.argument_key_comparison(count, 'count', params)
            # print('count:', count) # для отладки

            fields = scrapingTools.argument_key_comparison(fields, 'fields', params)
            # print('fields:', fields) # для отладки

            offset = scrapingTools.argument_key_comparison(offset, 'offset', params)
            # print('offset:', offset) # для отладки

            owner_id = scrapingTools.argument_key_comparison(owner_id, 'owner_id', params)
            # print('owner_id:', owner_id) # для отладки

            post_id = scrapingTools.argument_key_comparison(post_id, 'post_id', params)
            # print('post_id:', post_id) # для отладки

            if version_api is not None: version_api = scrapingTools.argument_key_comparison(version_api, 'v', params)
            elif 'v' in params.keys(): version_api = params['v']
            # print('v:', v) # для отладки

            if not params_extra: # если params_extra НЕ извлечены из Temporal, то попробовать извлечь их из params
                params_extra = {key: value for key, value in params.items() if key not in KEYS_BASIC}
                    # всё, что осталось -- пользовательские аргументы метода
    
                params_extra = {key: value for key, value in params_extra.items() if value is not None}

    if api_keyS and access_token: # если и сохранённые ранее ключи нашлись, и пользователем подан ещё один,..
        api_keyS.append(access_token) # .. они соединяются
        api_keyS = list(dict.fromkeys(api_keyS))

    if comment_id:
        if type(comment_id) != str: comment_id = str(comment_id)
    # print('comment_id:', comment_id) # для отладки

    if count:
        if not isinstance(count, int): count = int(count)
        count = max(1, min(abs(count), 100))
    else: count = 100
    # print('count:', count) # для отладки

    if not offset: offset = 0
    elif offset is not None:
        if not isinstance(offset, int): offset = int(offset)
    # print('offset:', offset) # для отладки
        
    if owner_id:
        if type(owner_id) != str: owner_id = str(owner_id)
    # print('owner_id:', owner_id) # для отладки

    if post_id:
        if type(post_id) != str: post_id = str(post_id)
    # print('post_id:', post_id) # для отладки

    if version_api is None: version_api = scrapingVK_tools.version_api_vk() # если version_api никак не передан пользователем, используется запасной вариант
    # print('v:', v) # для отладки

# На выходе аргументы + params_extra . Приоритет определён при первой подаче аргументов и словаря params, этот приоритет транслируется через в Temporal, следовательно, при извлечении из Temporal перепроверять приоритет не требуется

    if not silentMode:
        if not experiencedMode: print(
'''    Для исполнения скрипта не обязательны пререквизиты (предшествующие скрипты и файлы с данными). Но от пользователя требуется предварительно получить API key для авторизации в API ВК (см. примерную инструкцию: https://docs.google.com/document/d/1IiIWweiLP1GDl_f4yyhJO2F4K_RceTc3OSqMYotCXVg ). Для получения API key следует создать приложение и из него скопировать сервисный ключ. Приложение -- это как бы аккаунт для предоставления ему разных уровней авторизации (учётных данных, или Credentials) для доступа к содержимому ВК. Авторизация сервисным ключом позволяет использовать некоторые методы API -- в документации API ВК ( https://dev.vk.com/ru/method ) они помечены серым кружком (одним или в сочетании с кружками другого цвета). Его достаточно, если выполнять действия, которые были бы доступны Вам как обычному пользователю ВК: посмотреть открытые персональные и групповые страницы, почитать комментарии и т.п. Если же Вы хотите выполнить действия вроде удаления поста из чужого аккаунта, то Вам потребуется дополнительная авторизация.
ВК может ограничить действие Вашего ключа или вовсе заблокировать его, если сочтёт, что Вы злоупотребляете автоматизированным доступом.''')

        print(
f'''    Скрипт нацелен на выгрузку комментариев к постам ВК методом его API {method} . Причём количество выгружаемых постов максимизируется посредством offset .
Для корректного исполнения скрипта просто следуйте инструкциям в возникающих по ходу его исполнения сообщениях. Скрипт исполняется и под MC OS, и под Windows.
Преимущества скрипта перед выгрузкой контента из ВК вручную: гораздо быстрее, гораздо большее количество контента, его организация в формате таблицы Excel. Преимущества скрипта перед выгрузкой контента через непосредственно API ВК: гораздо быстрее, гораздо большее количество контента, не требуется тщательно изучать обширную и при этом неполную документацию методов API ВК''')

        if not experiencedMode:
            try: input('--- После прочтения этой инструкции нажмите Enter')
            except EOFError:
                print('Похоже, исполняюсь неинтерактивной среде (например, CI или cron), поэтому включаю silentMode')
                decision = ''
                silentMode = True

# 2.0.2 Пользовательские настройки запроса к API ВК
    if not silentMode: # если основная функция этого модуля явлется частью другой функции, запрос данных не требуется -- они будут переданы
    # <Диалог с пользователем>
        if not owner_id or not post_id: # если пользователь не подал эти аргументы в рамках experiencedMode
            if not owner_id:
                print(
'''Скрипт умеет искать комментарии к постам открытых страниц
--- Введите ID интересующей страницы (персональной и группы), после чего нажмите Enter''')

                try: owner_id = input()
                except EOFError:
                    print('Похоже, исполняюсь неинтерактивной среде (например, CI или cron), поэтому включаю silentMode')
                    owner_id = ''
                    silentMode = True

                if owner_id == '': owner_id = None # для единообразия
                else: print('')

            if not post_id:
                print(
'''Скрипт умеет искать комментарии к постам открытых страниц
--- Введите ID интересующего поста, после чего нажмите Enter''')

                try: post_id = input()
                except EOFError:
                    print('Похоже, исполняюсь неинтерактивной среде (например, CI или cron), поэтому включаю silentMode')
                    post_id = ''
                    silentMode = True

                if post_id == '': post_id = None # для единообразия
                else: print('')

                if folder_file: print(
'ВАЖНО! В результате исполнения его скрипта данные из указанного Вами файла', folder_file, 'будут дополнены актуальными данными из выдачи скрипта',
'(возможно появление новых объектов и новых столбцов, а также актуализация содержимого столбцов),',
'поэтому, вероятно, следует ввести те же ID, что и при формировании указанного Вами файла')
    # </Диалог с пользователем>

    if not owner_id: owner_id = '80054288' # моя страница
    if not post_id: post_id = '1' # первый пост на странице

    # Сложная часть имени будущих директорий и файлов
    complicatedNamePart = '_VK'
    if comment_id: complicatedNamePart += '_' + comment_id if len(comment_id) < 50 else '_' + comment_id[:50]
    complicatedNamePart += '_' + owner_id if len(owner_id) < 50 else '_' + owner_id[:50]
    complicatedNamePart += '_' + post_id if len(post_id) < 50 else '_' + post_id[:50]
    # print('complicatedNamePart', complicatedNamePart)

# 2.1 Первичный сбор контента методом wall.getComments
    iteration = 1 # номер итерации применения текущего метода
    pause = 0.25
    if not silentMode:
        print(f'В этой части функции используются следующие аргументы метода {method} API ВК: count, fields, offset, owner_id, post_id и другие аргументы, которые пользователь может подать через params')
        # print('experiencedMode:', experiencedMode) # для отладки
        if not experiencedMode: input('--- После прочтения этой инструкции нажмите Enter')
        print('') # для отступа

    try: # обработать сигнал прерывания, поданный на любом этапе сбора данных
# 2.1.0 Первое обращение к API
        while True:
            itemS_additional, goS, iteration, keyOrder, pause, response = wallGetCommentsCore(api_keyS,
                                                                                              comment_id=comment_id,
                                                                                              count=count,
                                                                                              fields=fields,
                                                                                              iteration=iteration,
                                                                                              keyOrder=keyOrder,
                                                                                              offset=offset,
                                                                                              owner_id=owner_id,
                                                                                              params_extra=params_extra,
                                                                                              pause=pause,
                                                                                              post_id=post_id,
                                                                                              silentMode=silentMode,
                                                                                              version_api=version_api)

            # После самого первого исполнения wallGetCore iteration == 2
            # print('goS:', goS) # для отладки
            if not goS or goS and len(itemS_additional) > 0: # сигнал остановиться и число выгруженных постов не важно; ИЛИ сигнала остановиться нет, а выгруженные посты есть
                # в первом случае dfsProcessor завешит скрипт и создаст Temporal-снимок, во втором -- объединит свежевыгруженные посты с ранее выгруженными
                # Вариантов сигнала в этом и аналогичном скриптах три: len(itemS_additional) > 0 , not goS , 'next_from' is not in response.keys()

                itemS = dfsProcessor(complicatedNamePart,
                                     folder,
                                     itemS_additional,
                                     itemS,
                                     fields,
                                     fileFormatChoice,
                                     goS, # единственная из функций, принимающая этот аргумент
                                     method,
                                     momentCurrent,
                                     offset,
                                     owner_id,
                                     params_extra,
                                     post_id,
                                     silentMode)

                if silentMode and not goS: return itemS # поскольку при silentMode внутри dfsProcessor не происходит sys.exit() ; завершение исполнения скрипта вне dfsProcessor после сохранения в нём Temporal-снимка

                offset += count
                time.sleep(pause)

            if goS and len(itemS_additional) == 0: # сигнала остановиться нет, но и выгруженных постов нет
                if not silentMode: print(
f'''{'Дополнительных' if iteration > 2 else 'Искомых'} комментариев к посту на странице из Вашего запроса, увы, ноль, поэтому нет смысла в продолжении исполнения скрипта{'' if iteration > 2 else '. Что можно сделать для выгрузки комментариев? Поменяйте настройки запроса и запустите скрипт с начала'}''')
                if iteration > 2:
# 2.1.2 Экспорт выгрузки метода wall.getComments и финальное завершение скрипта
                    df2file.df2fileShell(complicatedNamePart,
                                         df=itemS,
                                         fileFormatChoice=fileFormatChoice,
                                         folder=folder,
                                         method=method.split('.')[0] + method.split('.')[1][:1].upper() + method.split('.')[1][1:] if '.' in method else method, # чтобы избавиться от лишней точки в имени файла
                                         momentCurrent=momentCurrent,
                                         silentMode=silentMode)

                    if not silentMode: 
                        print('Скрипт исполнен. Модуль создан при финансовой поддержке Российского научного фонда по гранту 22-28-20473')
                        if folderWithTemporal:
                            if os.path.exists(folderWithTemporal):
                                # print('folderWithTemporal:', folderWithTemporal) # для отладки
                                print(
'''Поскольку данные, сохранённые при одном из прошлых запусков скрипта в директорию Temporal, успешно использованы, можно удалить её во избежание путаницы при следующих запусках скрипта
--- Если хотите их удалить, введите 'R' и нажмите Enter''')

                            try: decision = input()
                            except EOFError:
                                print('Похоже, исполняюсь неинтерактивной среде (например, CI или cron), поэтому включаю silentMode')
                                decision = ''
                                silentMode = True

                            if decision.lower().strip() == 'r': shutil.rmtree(folderWithTemporal, ignore_errors=True)
                        if fields: print(
f'''
Чтобы распаковать JSON из любого столбца, содержащего этот формат, в отдельный датафрейм, используйте такой код:
import pandas
column = 'Имя_столбца'
JSONS = []
for cellContent in Исходный_датафрейм[column].dropna():
    JSONS.extend(cellContent)
    Новый_датафрейм = pandas.json_normalize(JSONS).drop_duplicates('id').reset_index(drop=True)
''')

                if returnDfs or silentMode: return itemS
                else:
                    with warnings.catch_warnings():
                        warnings.simplefilter('ignore')
                        if not silentMode: print(
'''Сейчас появится надпись: 'An exception has occurred, use %tb to see the full traceback.\nSystemExit' -- так и должно быть.
Модуль создан при финансовой поддержке Российского научного фонда по гранту 22-28-20473''')

                        sys.exit()

    except (Exception, KeyboardInterrupt) as excptn: # обработать прерывания по воле пользователя или ошибок
        # ^ SystemExit намеренно не ловится, чтобы работал sys.exit() из dfsProcessor

        print(f"{type(excptn).__name__}: {str(excptn).split('Stacktrace:')[0].strip()}") # для отладки
        print(traceback.format_exc().split('Stacktrace:')[0].strip()) # показ точной строчки кода с ошибкой

        itemS = dfsProcessor(complicatedNamePart,
                             df_additional=itemS_additional,
                             df_in=itemS, # даже если itemS пуст, есть смысл сделать Temporal-снимок ради сохранения пользовательских аргументов
                             fields=fields,
                             fileFormatChoice=fileFormatChoice,
                             folder=folder,
                             goS=False, # единственная из функций, принимающая этот аргумент
                             method=method,
                             momentCurrent=momentCurrent,
                             offset=offset,
                             owner_id=owner_id,
                             params_extra=params_extra,
                             post_id=post_id,
                             silentMode=silentMode)

        if returnDfs or silentMode: return itemS
# Задачи
# 1. Добавить режим без сохранения
# 2. Добавить скрапинг тредов
