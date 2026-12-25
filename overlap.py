"""Check comparable public identifiers without private membership lookups."""
from hashlib import sha256
from collections import defaultdict
from replay import read


def token(kind, value):
    return sha256(f'017a:{kind}:{value}'.encode()).hexdigest()


def main():
    seen = defaultdict(set)
    for i in ('006a','008a','011a','015b','017a','018e','018f'):
        path = f'cache/{i}/{i}_index.json' if i<'015b' else f'manifests/{i}_index.json'
        records = read(path)
        current = defaultdict(set)
        for r in records:
            current['jpeg'].add(r.get('jpeg',r.get('file_sha256')))
            current['rgb'].add(r.get('rgb',r.get('decoded_rgb_sha256')))
            if i=='006a':
                continue
            if i<'017a':
                current['photo'].add(token('photo',r['flickr_photo_id']))
                current['image'].add(token('image',r['coco_image_id']))
                current['annotations'].update(token('annotation',n) for n in r['caption_ids'])
            else:
                current['photo'].add(r['photo'])
                if i!='018f':
                    current['image'].add(r['image'])
                    current['annotations'].update(r['annotations'])
        print(i,len(records),'unique / intersection with earlier indexes')
        for k,values in current.items():
            assert None not in values
            common = len(seen[k]&values)
            print(k,len(values),common)
            if i>='015b':
                assert common==0 and len(values)==len(records)*(5 if k=='annotations' else 1)
            seen[k].update(values)


if __name__=='__main__':
    main()
