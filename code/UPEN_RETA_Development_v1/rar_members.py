"""Enumerate and selectively read only explicitly approved libarchive RAR names."""
from ctypes import CDLL,c_void_p,c_int,c_char_p,c_size_t,c_ssize_t,byref,create_string_buffer
from ctypes.util import find_library
L=CDLL(find_library('archive'))
def bind(name,ret,args):
    f=getattr(L,name);f.restype=ret;f.argtypes=args;return f
new=bind('archive_read_new',c_void_p,[])
filters=bind('archive_read_support_filter_all',c_int,[c_void_p])
rar=bind('archive_read_support_format_all',c_int,[c_void_p])
open_=bind('archive_read_open_filename',c_int,[c_void_p,c_char_p,c_size_t])
next_=bind('archive_read_next_header',c_int,[c_void_p,c_void_p])
name=bind('archive_entry_pathname',c_char_p,[c_void_p])
read=bind('archive_read_data',c_ssize_t,[c_void_p,c_void_p,c_size_t])
skip=bind('archive_read_data_skip',c_int,[c_void_p])
free=bind('archive_read_free',c_int,[c_void_p])
err=bind('archive_error_string',c_char_p,[c_void_p])
def members(path,allowed=()):
    h=new();allowed=set(allowed)
    try:
        assert h
        filters(h);rar(h)
        assert open_(h,str(path).encode(),1<<15)==0,err(h)
        e=c_void_p(); seen=set()
        while True:
            code=next_(h,byref(e))
            if code==1:break
            assert code==0,err(h)
            n=name(e).decode().replace('\\','/')
            assert n not in seen;seen.add(n)
            if n not in allowed:
                assert skip(h)>=0,err(h)
                yield n,None
                continue
            buf=create_string_buffer(1<<16);b=bytearray()
            while True:
                k=read(h,buf,len(buf))
                assert k>=0,err(h)
                if not k:break
                b.extend(buf.raw[:k]);assert len(b)<64*(1<<20)
            yield n,bytes(b)
        assert allowed<=seen
    finally:
        free(h)
if __name__=='__main__':
    from pathlib import Path
    print('\n'.join(n for n,_ in members(Path('images.rar'))))
