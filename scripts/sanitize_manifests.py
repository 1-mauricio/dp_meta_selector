"""Troca por hash os domínios textuais dos manifestos, que copiavam dados de terceiros.

Um domínio é trocado se tiver algum valor com mais de 40 caracteres, um endereço ou mais de
100 valores. A cardinalidade, única informação do domínio usada nas metafeatures, não muda.
Uso: python scripts/sanitize_manifests.py ARQUIVO.csv [...]
"""
import csv, hashlib, json, re, sys
csv.field_size_limit(10**9)
EMAIL = re.compile(r'[\w.%+-]+@[\w.-]+\.\w{2,}')


def clean(domain):
    if len(domain) <= 100 and not any(len(v) > 40 or EMAIL.search(v) for v in domain):
        return domain
    out = [v if re.fullmatch(r'sha256:[0-9a-f]{16}', v) else
           'sha256:' + hashlib.sha256(v.encode()).hexdigest()[:16] for v in domain]
    assert len(set(out)) == len(set(domain))
    return out


def main(paths):
    for path in paths:
        with open(path, newline='', encoding='utf-8') as f:
            reader = csv.DictReader(f); fields = reader.fieldnames; rows = list(reader)
        changed = 0
        for row in rows:
            schema = json.loads(row['public_schema_json'])
            new = [clean(d) for d in schema['nominal_domains']]
            if new != schema['nominal_domains']:
                assert [len(d) for d in new] == [len(d) for d in schema['nominal_domains']]
                schema['nominal_domains'] = new; changed += 1
                row['public_schema_json'] = json.dumps(schema, ensure_ascii=False, sort_keys=True)
        if changed:
            with open(path, 'w', newline='', encoding='utf-8') as f:
                w = csv.DictWriter(f, fields, lineterminator='\n'); w.writeheader(); w.writerows(rows)
        print(path, changed)


if __name__ == '__main__':
    main(sys.argv[1:])
