#import <Foundation/Foundation.h>
#include "ds4_ergo_tokenizer.h"
#include <stdio.h>
#include <ctype.h>
#include <stdlib.h>
#include <string.h>

enum { ERGO_VOCAB = 262144 };
typedef struct { uint32_t rank, result; } ergo_merge;
typedef struct { char *text; size_t len; int id, next; } ergo_added;
struct ds4_ergo_tokenizer {
    CFDictionaryRef vocab, merges;
    char *pieces[ERGO_VOCAB];
    ergo_added *added;
    size_t added_count;
    int first_added[256], fallback[256];
};

static NSNumber *pair_key(uint32_t a, uint32_t b) {
    return @(((uint64_t)a << 32) | b);
}

static NSData *unprefix(NSString *string) {
    NSData *data = [string dataUsingEncoding:NSUTF8StringEncoding];
    if (!data.length) return nil;
    return [data subdataWithRange:NSMakeRange(1, data.length - 1)];
}

static bool load_vocab(ds4_ergo_tokenizer *t, NSDictionary *model,
                        NSArray *added) {
    NSArray *entries = model[@"vocab"];
    NSArray *merges = model[@"merges"];
    if (![entries isKindOfClass:NSArray.class] || entries.count != ERGO_VOCAB * 2 ||
        ![merges isKindOfClass:NSArray.class] || ![added isKindOfClass:NSArray.class])
        return false;
    NSMutableDictionary<NSData *, NSNumber *> *vocab =
        [NSMutableDictionary dictionaryWithCapacity:ERGO_VOCAB];
    t->vocab = CFBridgingRetain(vocab);
    for (NSUInteger i = 0; i < entries.count; i += 2) {
        NSString *piece = entries[i];
        NSNumber *n = entries[i + 1];
        if (![piece isKindOfClass:NSString.class] || ![n isKindOfClass:NSNumber.class])
            return false;
        int id = n.intValue;
        if (id < 0 || id >= ERGO_VOCAB || t->pieces[id]) return false;
        NSData *key = unprefix(piece);
        if (!key.length || memchr(key.bytes, 0, key.length) || vocab[key]) return false;
        t->pieces[id] = strndup(key.bytes, key.length);
        if (!t->pieces[id]) return false;
        vocab[key] = n;
    }
    NSMutableDictionary *map = [NSMutableDictionary dictionaryWithCapacity:merges.count];
    for (NSUInteger rank = 0; rank < merges.count; rank++) {
        @autoreleasepool {
            NSArray *pair = merges[rank];
            if (![pair isKindOfClass:NSArray.class] || pair.count != 2 ||
                ![pair[0] isKindOfClass:NSString.class] ||
                ![pair[1] isKindOfClass:NSString.class]) return false;
            NSData *left = unprefix(pair[0]), *right = unprefix(pair[1]);
            NSNumber *a = vocab[left], *b = vocab[right];
            NSMutableData *joined = [left mutableCopy];
            [joined appendData:right];
            NSNumber *result = vocab[joined];
            if (!a || !b || !result || rank > UINT32_MAX) return false;
            ergo_merge merge = {(uint32_t)rank, result.unsignedIntValue};
            map[pair_key(a.unsignedIntValue, b.unsignedIntValue)] =
                [NSData dataWithBytes:&merge length:sizeof(merge)];
        }
    }
    t->merges = CFBridgingRetain(map);
    t->added = calloc(added.count, sizeof(*t->added));
    if (!t->added) return false;
    for (unsigned i = 0; i < 256; i++) {
        t->first_added[i] = -1;
        NSNumber *id = vocab[[[NSString stringWithFormat:@"<0x%02X>", i] dataUsingEncoding:NSUTF8StringEncoding]];
        if (!id) return false;
        t->fallback[i] = id.intValue;
    }
    for (NSDictionary *record in added) {
        if (![record isKindOfClass:NSDictionary.class]) return false;
        NSString *piece = record[@"content"];
        NSNumber *id = record[@"id"];
        if (![piece isKindOfClass:NSString.class] || ![id isKindOfClass:NSNumber.class] ||
            ![id isEqual:vocab[[piece dataUsingEncoding:NSUTF8StringEncoding]]] || [record[@"lstrip"] boolValue] ||
            [record[@"rstrip"] boolValue] || [record[@"single_word"] boolValue]) return false;
        char *text = strdup(piece.UTF8String);
        if (!text || !*text) { free(text); return false; }
        unsigned first = (unsigned char)text[0];
        t->added[t->added_count] = (ergo_added){text, strlen(text), id.intValue, t->first_added[first]};
        t->first_added[first] = (int)t->added_count++;
    }
    return true;
}

/* The JSON implementation treats a leading BOM as encoding metadata and
 * dictionaries collapse some distinct Unicode spellings. Prefix each vocab
 * and merge string during JSON parsing and use its exact UTF-8 bytes as keys. */
static NSRange json_field(NSData *data, NSString *key) {
    NSData *field = [[NSString stringWithFormat:@"\"%@\"", key]
                     dataUsingEncoding:NSUTF8StringEncoding];
    return [data rangeOfData:field options:0 range:NSMakeRange(0, data.length)];
}

static NSData *tokenizer_json_bytes(NSData *source) {
    if (!source.length) return nil;
    NSRange vocab = json_field(source, @"vocab");
    NSRange merges = json_field(source, @"merges");
    if (vocab.location == NSNotFound || merges.location == NSNotFound ||
        vocab.location >= merges.location) return nil;
    NSMutableData *out = [NSMutableData dataWithCapacity:source.length];
    const unsigned char *bytes = source.bytes;
    NSUInteger i = 0;
    for (unsigned field = 0; field < 2; field++) {
        NSRange match = field ? merges : vocab;
        NSUInteger start = NSMaxRange(match);
        while (start < source.length && isspace(bytes[start])) start++;
        if (start == source.length || bytes[start++] != ':') return nil;
        while (start < source.length && isspace(bytes[start])) start++;
        if (start == source.length || bytes[start] != (field ? '[' : '{')) return nil;
        [out appendBytes:bytes + i length:start - i];
        [out appendBytes:"[" length:1];
        i = start + 1;
        bool quoted = false;
        unsigned depth = 1;
        for (; i < source.length && depth; i++) {
            unsigned char c = bytes[i];
            if (quoted && c == '\\') {
                if (i + 1 >= source.length) return nil;
                [out appendBytes:bytes + i length:2];
                i++;
                continue;
            }
            if (c == '"') {
                if (!quoted) [out appendBytes:"\"x" length:2];
                else [out appendBytes:&c length:1];
                quoted = !quoted;
                continue;
            }
            if (!quoted) {
                if (!field && c == ':') c = ',';
                else if (!field && c == '}') { c = ']'; depth--; }
                else if (field && c == '[') depth++;
                else if (field && c == ']') depth--;
                else if (!field && (c == '{' || c == '[')) return nil;
            }
            [out appendBytes:&c length:1];
        }
        if (depth) return nil;
    }
    [out appendBytes:bytes + i length:source.length - i];
    return out;
}

ds4_ergo_tokenizer *ds4_ergo_tokenizer_open(const char *snapshot, char *err, size_t errlen) {
    @autoreleasepool {
        NSString *root = snapshot ? [NSString stringWithUTF8String:snapshot] : nil;
        NSString *path = [root stringByAppendingPathComponent:@"tokenizer.json"];
        NSData *data = path ? tokenizer_json_bytes([NSData dataWithContentsOfFile:path]) : nil;
        NSDictionary *json = data ? [NSJSONSerialization JSONObjectWithData:data options:0 error:NULL] : nil;
        if (![json isKindOfClass:NSDictionary.class]) json = nil;
        NSDictionary *model = json[@"model"];
        if (![model isKindOfClass:NSDictionary.class]) model = nil;
        NSDictionary *norm = json[@"normalizer"];
        if (![norm isKindOfClass:NSDictionary.class]) norm = nil;
        NSDictionary *pattern = norm[@"pattern"];
        if (![pattern isKindOfClass:NSDictionary.class]) pattern = nil;
        if (![@"BPE" isEqual:model[@"type"]] || ![model[@"byte_fallback"] isEqual:@YES] ||
            ![@"<unk>" isEqual:model[@"unk_token"]] ||
            ![@"Replace" isEqual:norm[@"type"]] || ![@" " isEqual:pattern[@"String"]] ||
            ![@"▁" isEqual:norm[@"content"]] || ![json[@"pre_tokenizer"] isEqual:NSNull.null]) {
            snprintf(err, errlen, "Ergo: missing or incompatible tokenizer.json");
            return NULL;
        }
        ds4_ergo_tokenizer *t = calloc(1, sizeof(*t));
        if (t && load_vocab(t, model, json[@"added_tokens"])) return t;
        ds4_ergo_tokenizer_close(t);
        snprintf(err, errlen, "Ergo: invalid tokenizer vocabulary or merges");
        return NULL;
    }
}

void ds4_ergo_tokenizer_close(ds4_ergo_tokenizer *t) {
    if (!t) return;
    if (t->vocab) CFRelease(t->vocab);
    if (t->merges) CFRelease(t->merges);
    for (unsigned i = 0; i < ERGO_VOCAB; i++) free(t->pieces[i]);
    for (size_t i = 0; i < t->added_count; i++) free(t->added[i].text);
    free(t->added);
    free(t);
}

typedef struct { int id, previous, next; } symbol;
typedef struct { ergo_merge merge; int left, right, a, b; } edge;

static bool earlier(edge a, edge b) {
    return a.merge.rank < b.merge.rank ||
           (a.merge.rank == b.merge.rank && a.left < b.left);
}

static void push_edge(const ds4_ergo_tokenizer *t, symbol *nodes, int left,
                       edge *heap, size_t *count) {
    if (left < 0 || nodes[left].next < 0) return;
    const int right = nodes[left].next;
    @autoreleasepool {
        NSNumber *key = pair_key((uint32_t)nodes[left].id, (uint32_t)nodes[right].id);
        CFDataRef data = CFDictionaryGetValue(t->merges, (__bridge CFNumberRef)key);
        if (!data) return;
        edge e = {.left = left, .right = right, .a = nodes[left].id, .b = nodes[right].id};
        memcpy(&e.merge, CFDataGetBytePtr(data), sizeof(e.merge));
        size_t i = (*count)++;
        while (i && earlier(e, heap[(i - 1) / 2])) {
            heap[i] = heap[(i - 1) / 2];
            i = (i - 1) / 2;
        }
        heap[i] = e;
    }
}

static edge pop_edge(edge *heap, size_t *count) {
    edge head = heap[0], last = heap[--*count];
    size_t i = 0;
    while (2*i + 1 < *count) {
        size_t child = 2*i + 1;
        if (child + 1 < *count && earlier(heap[child + 1], heap[child])) child++;
        if (!earlier(heap[child], last)) break;
        heap[i] = heap[child];
        i = child;
    }
    if (*count) heap[i] = last;
    return head;
}

static void encode_span(const ds4_ergo_tokenizer *t, const char *bytes, size_t len,
                         ds4_tokens *out) {
    if (!len) return;
    if (len > INT_MAX || len > SIZE_MAX / (3 * sizeof(edge))) abort();
    symbol *nodes = malloc(len * sizeof(*nodes));
    edge *heap = malloc(3 * len * sizeof(*heap));
    if (!nodes || !heap) abort();
    int n = 0;
    for (size_t i = 0; i < len;) {
        @autoreleasepool {
            unsigned char c = (unsigned char)bytes[i];
            size_t width = c < 0x80 ? 1 : c < 0xe0 ? 2 : c < 0xf0 ? 3 : 4;
            if (width > len - i) width = 1;
            NSData *piece = [NSData dataWithBytes:bytes + i length:width];
            NSNumber *id = CFDictionaryGetValue(t->vocab, (__bridge CFDataRef)piece);
            if (id) {
                nodes[n] = (symbol){id.intValue, n - 1, n + 1};
                n++;
            } else {
                for (size_t j = 0; j < width; j++) {
                    nodes[n] = (symbol){t->fallback[(unsigned char)bytes[i+j]], n - 1, n + 1};
                    n++;
                }
            }
            i += width;
        }
    }
    nodes[n - 1].next = -1;
    size_t count = 0;
    for (int i = 0; i < n - 1; i++) push_edge(t, nodes, i, heap, &count);
    while (count) {
        edge e = pop_edge(heap, &count);
        symbol *a = &nodes[e.left], *b = &nodes[e.right];
        if (a->next != e.right || a->id != e.a || b->id != e.b) continue;
        a->id = (int)e.merge.result;
        a->next = b->next;
        if (b->next >= 0) nodes[b->next].previous = e.left;
        b->id = -1;
        b->next = -1;
        push_edge(t, nodes, a->previous, heap, &count);
        push_edge(t, nodes, e.left, heap, &count);
    }
    for (int i = 0; i >= 0; i = nodes[i].next) ds4_tokens_push(out, nodes[i].id);
    free(heap);
    free(nodes);
}

void ds4_ergo_tokenize(const ds4_ergo_tokenizer *t, const char *text, ds4_tokens *out) {
    if (!t || !text || !out) return;
    size_t input_bytes = strlen(text);
    if (input_bytes > (SIZE_MAX - 1) / 3) abort();
    char *normalized = malloc(input_bytes * 3 + 1);
    if (!normalized) abort();
    size_t len = 0;
    for (size_t i = 0; i < input_bytes; i++) {
        if (text[i] == ' ') {
            memcpy(normalized + len, "▁", 3);
            len += 3;
        } else normalized[len++] = text[i];
    }
    size_t begin = 0;
    for (size_t i = 0; i < len;) {
        const ergo_added *best = NULL;
        for (int j = t->first_added[(unsigned char)normalized[i]]; j >= 0;
             j = t->added[j].next) {
            const ergo_added *candidate = &t->added[j];
            if ((!best || candidate->len > best->len) && candidate->len <= len - i &&
                !memcmp(normalized + i, candidate->text, candidate->len)) best = candidate;
        }
        if (!best) { i++; continue; }
        encode_span(t, normalized + begin, i - begin, out);
        ds4_tokens_push(out, best->id);
        i += best->len;
        begin = i;
    }
    encode_span(t, normalized + begin, len - begin, out);
    free(normalized);
}

char *ds4_ergo_token_text(const ds4_ergo_tokenizer *t, int id, size_t *len) {
    const char *piece = t && id >= 0 && id < ERGO_VOCAB ? t->pieces[id] : "";
    size_t size = strlen(piece);
    char *out = malloc(size + 1);
    if (!out) abort();
    size_t n = 0;
    if (size == 6 && !memcmp(piece, "<0x", 3) && piece[5] == '>' &&
        t->fallback[strtoul(piece + 3, NULL, 16) % 256] == id) {
        out[n++] = (char)strtoul(piece + 3, NULL, 16);
    } else {
        for (size_t i = 0; i < size;) {
            if (size - i >= 3 && !memcmp(piece + i, "▁", 3)) {
                out[n++] = ' ';
                i += 3;
            } else out[n++] = piece[i++];
        }
    }
    out[n] = 0;
    if (len) *len = n;
    return out;
}
