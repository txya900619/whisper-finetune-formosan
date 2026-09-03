"""Reference table of the Formosan indigenous language/dialect codes used across
formospeech/ntu_formosan_corpus, formospeech/ilrdf_dicts, formospeech/klokah and
formospeech/ithuan_formosan on huggingface.

Every row of those datasets carries a `lang_code` column whose value is one of the
codes below, and each dataset config is named after its `lang_code`. This table isn't
needed to load or filter the data (the datasets are self-describing), it exists so the
training scripts can validate `lang_code` values they encounter and to fix a stable,
human-readable ordering for the language-ID classification head in the joint LID
training variant.

family: (family_name_en, family_name_zh)
code -> (family_key, dialect_name_zh)
"""

FAMILIES = {
    "ami": ("Amis", "阿美語"),
    "tay": ("Tayal", "泰雅語"),
    "pwn": ("Paiwan", "排灣語"),
    "bnn": ("Bunun", "布農語"),
    "pyu": ("Pinuyumayan", "卑南語"),
    "dru": ("Rukai", "魯凱語"),
    "tsu": ("Cou", "鄒語"),
    "xsy": ("SaySiyat", "賽夏語"),
    "tao": ("Yami", "雅美語"),
    "ssf": ("Thau", "邵語"),
    "ckv": ("Kebalan", "噶瑪蘭語"),
    "trv": ("Truku/Seediq", "太魯閣語/賽德克語"),
    "szy": ("Sakizaya", "撒奇萊雅語"),
    "sxr": ("Hla'alua", "拉阿魯哇語"),
    "xnb": ("Kanakanavu", "卡那卡那富語"),
}

# lang_code -> (family_key, dialect_name_zh)
FORMOSAN_LANG_CODES = {
    "ami-x-iams": ("ami", "南勢阿美語"),
    "ami-x-skl": ("ami", "秀姑巒阿美語"),
    "ami-x-pswl": ("ami", "海岸阿美語"),
    "ami-x-frng": ("ami", "馬蘭阿美語"),
    "ami-x-pld": ("ami", "恆春阿美語"),
    "tay-x-sql": ("tay", "賽考利克泰雅語"),
    "tay-x-sul": ("tay", "澤敖利泰雅語"),
    "tay-x-cql": ("tay", "四季泰雅語"),
    "tay-x-kls": ("tay", "宜蘭澤敖利泰雅語"),
    "tay-x-mtuw": ("tay", "汶水泰雅語"),
    "tay-x-plngw": ("tay", "萬大泰雅語"),
    "pwn-x-kcdsn": ("pwn", "東排灣語"),
    "pwn-x-vnrn": ("pwn", "北排灣語"),
    "pwn-x-pnvn": ("pwn", "中排灣語"),
    "pwn-x-ynvl": ("pwn", "南排灣語"),
    "bnn-x-td": ("bnn", "卓群布農語"),
    "bnn-x-bkh": ("bnn", "卡群布農語"),
    "bnn-x-vtn": ("bnn", "丹群布農語"),
    "bnn-x-bnz": ("bnn", "巒群布農語"),
    "bnn-x-isbk": ("bnn", "郡群布農語"),
    "pyu-x-pym": ("pyu", "南王卑南語"),
    "pyu-x-ktrp": ("pyu", "知本卑南語"),
    "pyu-x-mkzy": ("pyu", "西群卑南語"),
    "pyu-x-ksvk": ("pyu", "建和卑南語"),
    "dru-x-trmk": ("dru", "東魯凱語"),
    "dru-x-ngdr": ("dru", "霧臺魯凱語"),
    "dru-x-lbw": ("dru", "大武魯凱語"),
    "dru-x-kgdv": ("dru", "多納魯凱語"),
    "dru-x-tldr": ("dru", "茂林魯凱語"),
    "dru-x-opnh": ("dru", "萬山魯凱語"),
    "tsu": ("tsu", "鄒語"),
    "xsy": ("xsy", "賽夏語"),
    "tao": ("tao", "雅美語"),
    "ssf": ("ssf", "邵語"),
    "ckv": ("ckv", "噶瑪蘭語"),
    "trv-x-truku": ("trv", "太魯閣語"),
    "szy": ("szy", "撒奇萊雅語"),
    "trv-x-td": ("trv", "都達賽德克語"),
    "trv-x-tgdy": ("trv", "德固達雅賽德克語"),
    "trv-x-trk": ("trv", "德鹿谷賽德克語"),
    "sxr": ("sxr", "拉阿魯哇語"),
    "xnb": ("xnb", "卡那卡那富語"),
}

# Stable, sorted ordering for anything that needs a fixed class index (e.g. the
# language-ID head in fine-tune_on_formosan_dialects_with_lid.py).
SORTED_LANG_CODES = sorted(FORMOSAN_LANG_CODES)
