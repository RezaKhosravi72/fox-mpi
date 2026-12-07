# Fox's algorithm -- build
#   make                         own cache-tiled kernel
#   make BLAS=1                  local products with cblas_dgemm (-lopenblas)
#   make BLAS=1 BLASLIB="-L/path -lopenblas"
#   make test                    correctness suite (needs Python + NumPy)
CC      ?= mpicc
CC      := mpicc
ARCH    ?= -mcpu=native
CFLAGS  ?= -O3 $(ARCH) -std=c11 -Wall -Wextra
BLASLIB ?= -lopenblas
LDLIBS  := -lm

ifeq ($(BLAS),1)
  CFLAGS += -DUSE_CBLAS
  LDLIBS += $(BLASLIB)
endif

fox: src/fox.c
	$(CC) $(CFLAGS) -o $@ $< $(LDLIBS)

test: fox
	python3 tests/test_fox.py

clean:
	rm -f fox

.PHONY: test clean
