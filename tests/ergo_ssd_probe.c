/* An I/O experiment, not a model benchmark. Replicate one real expert into
 * distinct file extents, then read shuffled expert-sized records with the OS
 * file cache bypassed. No page-cache hit is counted as an expert-cache hit. */
#define _DARWIN_C_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <libproc.h>
#include <sys/resource.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

enum { SLOTS=128, READS=512, MAX_WORKERS=8 };
static const size_t expert_bytes=34u*1024u*1024u;
static int disk_fd, failed;
static uint32_t next_read, order[READS];
static uint64_t checksums[MAX_WORKERS];
static pthread_mutex_t lock=PTHREAD_MUTEX_INITIALIZER;
static double now(void) { struct timespec ts;clock_gettime(CLOCK_MONOTONIC,&ts);return ts.tv_sec+ts.tv_nsec*1e-9; }
static int read_record(int fd,void *dst,size_t n,off_t off) {
    size_t done=0;while(done<n) {
        ssize_t r=pread(fd,(char *)dst+done,n-done,off+done);
        if(r<0 && errno==EINTR)continue;
        if(r<=0)return 0;
        done+=(size_t)r;
    }return 1;
}
static void *worker(void *arg) {
    uintptr_t id=(uintptr_t)arg;
    uint8_t *buf=malloc(expert_bytes);
    if(!buf) { pthread_mutex_lock(&lock);failed=1;pthread_mutex_unlock(&lock);return NULL; }
    for(;;) {
        pthread_mutex_lock(&lock);uint32_t task=next_read++;pthread_mutex_unlock(&lock);
        if(task>=READS)break;
        if(!read_record(disk_fd,buf,expert_bytes,(off_t)order[task]*expert_bytes)) {
            pthread_mutex_lock(&lock);failed=1;pthread_mutex_unlock(&lock);break;
        }
        // Touch a byte on every page after the read. All records were copied
        // from the source; compare the checksum after the timing interval.
        for(size_t j=0;j<expert_bytes;j+=4096)checksums[id]+=buf[j];
    }
    free(buf);return NULL;
}
int main(int argc,char **argv) {
    if(argc!=2) { fprintf(stderr,"usage: %s /path/to/extracted-expert.bin\n",argv[0]);return 2; }
    int source=open(argv[1],O_RDONLY);uint8_t *record=malloc(expert_bytes);
    if(source<0 || !record || !read_record(source,record,expert_bytes,0)) { perror("read expert");return 1; }
    close(source);uint64_t expected=0;for(size_t j=0;j<expert_bytes;j+=4096)expected+=record[j];expected*=READS;
    const char *dir=getenv("TMPDIR");if(!dir)dir="/tmp";
    char path[1024];snprintf(path,sizeof(path),"%s/ergo-ssd-probe-XXXXXX",dir);
    disk_fd=mkstemp(path);if(disk_fd<0) { perror("mkstemp");return 1; }
    // Unlink immediately so cancellation cannot leave a GiB scratch file.
    unlink(path);
    // Set before writing: F_NOCACHE does not evict pages already cached by
    // buffered writes. Setting it only before reads measures RAM bandwidth.
    if(fcntl(disk_fd,F_NOCACHE,1) || fcntl(disk_fd,F_RDAHEAD,0)) { perror("uncached IO");return 1; }
    for(unsigned i=0;i<SLOTS;i++) {
        size_t done=0;while(done<expert_bytes) {
            ssize_t w=write(disk_fd,record+done,expert_bytes-done);
            if(w<0 && errno==EINTR)continue;
            if(w<=0) { perror("write scratch");return 1; }done+=(size_t)w;
        }
    }
    free(record);
    if(fsync(disk_fd)) { perror("uncached IO");return 1; }
    uint32_t rng=123;
    for(unsigned i=0;i<READS;i++)order[i]=i%SLOTS;
    for(unsigned i=READS-1;i>0;i--) { rng=rng*1664525u+1013904223u;unsigned j=rng%(i+1),t=order[i];order[i]=order[j];order[j]=t; }
    printf("mode=F_NOCACHE,F_RDAHEAD=0 file_gib=%.5f record_mib=34 reads=%d data=replicated_real_expert\n",
        (double)SLOTS*expert_bytes/(1ull<<30),READS);
    puts("workers,seconds,gib_per_second,milliseconds_per_record_amortized,minimum_hit_rate_for_5_tps,disk_read_gib");
    for(unsigned n=1;n<=MAX_WORKERS;n*=2) {
        next_read=0;memset(checksums,0,sizeof(checksums));
        struct rusage_info_v4 before={0},after={0};
        if(proc_pid_rusage(getpid(),RUSAGE_INFO_V4,(rusage_info_t *)&before))return 1;
        double start=now();pthread_t threads[MAX_WORKERS];
        for(uintptr_t i=0;i<n;i++)if(pthread_create(&threads[i],NULL,worker,(void *)i))return 1;
        for(unsigned i=0;i<n;i++)pthread_join(threads[i],NULL);
        double elapsed=now()-start;
        if(proc_pid_rusage(getpid(),RUSAGE_INFO_V4,(rusage_info_t *)&after))return 1;
        uint64_t disk_bytes=after.ri_diskio_bytesread-before.ri_diskio_bytesread;
        if(disk_bytes<(uint64_t)READS*expert_bytes) { fprintf(stderr,"FAIL disk IO accounting: %llu < %llu\n",(unsigned long long)disk_bytes,(unsigned long long)READS*expert_bytes);return 1; }
        uint64_t checksum=0;for(unsigned i=0;i<n;i++)checksum+=checksums[i];
        if(failed || checksum!=expected) { fprintf(stderr,"FAIL uncached record verification\n");return 1; }
        double bandwidth=(double)READS*expert_bytes/(1ull<<30)/elapsed;
        printf("%u,%.6f,%.4f,%.3f,%.4f,%.5f\n",n,elapsed,bandwidth,1000*elapsed/READS,fmax(0,1-bandwidth/(16.734375*5)),(double)disk_bytes/(1ull<<30));
        fflush(stdout);
    }
    close(disk_fd);return 0;
}
