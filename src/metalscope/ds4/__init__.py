"""metalscope for models served by ds4 (antirez/ds4, C and Metal).

ds4 itself records (its metalscope build: a request's "scope" options make it write each forward's routing, stream
norms, what each layer changed in each stream, lenses and top 10, and add steering vectors); metalscope's shared
hosted/ package reads those records into the same traces and live stream as the oMLX integration. Here only what is
ds4's:

    host.py     ds4 as a hosted.Host: its families, routes, limits, how ds4-server is started behind the shared proxy
                (`metalscope ds4 serve`) and its server's answers
    build.py    `metalscope ds4 install`'s facts (hosted.build.Build): the commit metalscope.patch applies to, make

ds4-server is started with ``HOST.scope_dir()`` as ``--scope-dir`` and opens no scope file outside it.
"""
