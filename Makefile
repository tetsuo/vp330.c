CC ?= cc
CPPFLAGS ?=
# Do not use -ffast-math. It can disable checks for non-finite samples.
CFLAGS ?= -O3 -std=c11 -Wall -Wextra -Wpedantic -Wshadow -Wconversion -Wdouble-promotion
LDFLAGS ?=
LDLIBS ?= -lm
PYTHON ?= python3
INSTALL ?= install

PREFIX ?= $(HOME)/.local
DESTDIR ?=
BINDIR ?= $(PREFIX)/bin
MANDIR ?= $(PREFIX)/share/man

DSP = dsp.c
HEADERS = dsp.h
LIVE = live.c live.h

LIVE_AUDIO ?= $(if $(filter Darwin,$(shell uname -s)),1,0)
ifeq ($(LIVE_AUDIO),1)
LIVE_LIBS = -framework AudioToolbox
LIVE_INFO = live_info.plist
LIVE_FLAGS = -Wl,-sectcreate,__TEXT,__info_plist,$(LIVE_INFO)
LIVE_TEST = test-live
LIVE_SANITIZE = test-live-sanitize
else
LIVE_FLAGS = -DVP330_NO_LIVE
endif

.PHONY: all scalar test sanitize benchmark install uninstall clean

all: vp330

vp330: vp330.c $(DSP) $(HEADERS) $(LIVE) $(LIVE_INFO)
	$(CC) $(CPPFLAGS) $(CFLAGS) $(LDFLAGS) $(LIVE_FLAGS) -o $@ vp330.c $(DSP) live.c $(LDLIBS) $(LIVE_LIBS)

scalar: vp330-scalar

vp330-scalar: vp330.c $(DSP) $(HEADERS) $(LIVE) $(LIVE_INFO)
	$(CC) $(CPPFLAGS) -DVP330_FORCE_SCALAR $(CFLAGS) $(LDFLAGS) $(LIVE_FLAGS) -o $@ vp330.c $(DSP) live.c $(LDLIBS) $(LIVE_LIBS)

# The tests include dsp.c to access static functions. Do not link it twice.
test-dsp: test_dsp.c $(DSP) $(HEADERS)
	$(CC) $(CPPFLAGS) $(CFLAGS) $(LDFLAGS) -o $@ test_dsp.c $(LDLIBS)

test-dsp-scalar: test_dsp.c $(DSP) $(HEADERS)
	$(CC) $(CPPFLAGS) -DVP330_FORCE_SCALAR $(CFLAGS) $(LDFLAGS) -o $@ test_dsp.c $(LDLIBS)

bench: bench.c $(DSP) $(HEADERS)
	$(CC) $(CPPFLAGS) $(CFLAGS) $(LDFLAGS) -o $@ bench.c $(DSP) $(LDLIBS)

bench-scalar: bench.c $(DSP) $(HEADERS)
	$(CC) $(CPPFLAGS) -DVP330_FORCE_SCALAR $(CFLAGS) $(LDFLAGS) -o $@ bench.c $(DSP) $(LDLIBS)

benchmark: bench bench-scalar
	./bench
	./bench-scalar

test-dsp-sanitize: test_dsp.c $(DSP) $(HEADERS)
	$(CC) $(CPPFLAGS) $(CFLAGS) -O1 -g -fsanitize=address,undefined -fno-sanitize-recover=all $(LDFLAGS) -o $@ test_dsp.c $(LDLIBS)

test-dsp-scalar-sanitize: test_dsp.c $(DSP) $(HEADERS)
	$(CC) $(CPPFLAGS) -DVP330_FORCE_SCALAR $(CFLAGS) -O1 -g -fsanitize=address,undefined -fno-sanitize-recover=all $(LDFLAGS) -o $@ test_dsp.c $(LDLIBS)

ifeq ($(LIVE_AUDIO),1)
test-live: test_live.c $(DSP) $(HEADERS) $(LIVE)
	$(CC) $(CPPFLAGS) $(CFLAGS) $(LDFLAGS) -o $@ test_live.c $(DSP) $(LDLIBS) $(LIVE_LIBS)

test-live-sanitize: test_live.c $(DSP) $(HEADERS) $(LIVE)
	$(CC) $(CPPFLAGS) $(CFLAGS) -O1 -g -fsanitize=address,undefined -fno-sanitize-recover=all $(LDFLAGS) -o $@ test_live.c $(DSP) $(LDLIBS) $(LIVE_LIBS)
endif

sanitize: test-dsp-sanitize test-dsp-scalar-sanitize $(LIVE_SANITIZE)
	./test-dsp-sanitize
	./test-dsp-scalar-sanitize
	$(if $(LIVE_SANITIZE),./$(LIVE_SANITIZE),:)

test: vp330 vp330-scalar test-dsp test-dsp-scalar $(LIVE_TEST)
	./test-dsp
	./test-dsp-scalar
	$(if $(LIVE_TEST),./$(LIVE_TEST),:)
	$(PYTHON) test_cli.py

install: vp330 vp330.1
	$(INSTALL) -d "$(DESTDIR)$(BINDIR)" "$(DESTDIR)$(MANDIR)/man1"
	$(INSTALL) -m 755 vp330 "$(DESTDIR)$(BINDIR)/vp330"
	$(INSTALL) -m 644 vp330.1 "$(DESTDIR)$(MANDIR)/man1/vp330.1"

uninstall:
	rm -f "$(DESTDIR)$(BINDIR)/vp330" "$(DESTDIR)$(MANDIR)/man1/vp330.1"

clean:
	rm -f vp330 vp330-scalar test-dsp test-dsp-scalar test-dsp-sanitize test-dsp-scalar-sanitize bench bench-scalar test-live test-live-sanitize
	rm -rf test-dsp-sanitize.dSYM test-dsp-scalar-sanitize.dSYM test-live-sanitize.dSYM
