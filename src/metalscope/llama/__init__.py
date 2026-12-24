"""metalscope for models llama.cpp's llama-server serves (ggml-org/llama.cpp, C++; Metal on a Mac).

llama-server itself records (its metalscope build: a request's "scope" object makes it write each forward's stream and
write norms and the head's top 10, and add steering vectors as its control vector); metalscope's shared hosted/
package reads those records into the same traces and live stream as on oMLX and ds4. Here only what is llama.cpp's:

    host.py     llama.cpp as a hosted.Host: its families, routes, refused options and request fields, how llama-server
                is started behind the shared proxy (`metalscope llama serve`), its readiness
    build.py    `metalscope llama install`'s facts (hosted.build.Build): the commit metalscope.patch applies to, cmake

llama-server is started with ``HOST.scope_dir()`` as METALSCOPE_SCOPE_DIR and opens no scope file outside it.
"""
