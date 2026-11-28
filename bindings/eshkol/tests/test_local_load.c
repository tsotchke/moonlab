/* The executable intentionally has no link dependency on either library. */
#include <dlfcn.h>
#include <stdio.h>
#include <stdlib.h>

int main(int argc, char **argv)
{
    if (argc != 2 && argc != 3) return EXIT_FAILURE;

    void *core = NULL;
    if (argc == 3) {
        core = dlopen(argv[2], RTLD_NOW | RTLD_LOCAL);
        if (!core) {
            fprintf(stderr, "local core load failed: %s\n", dlerror());
            return EXIT_FAILURE;
        }
    }

    void *shim = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
    if (!shim) {
        fprintf(stderr, "local shim load failed: %s\n", dlerror());
        if (core) dlclose(core);
        return EXIT_FAILURE;
    }

    int result = EXIT_SUCCESS;
    if (!dlsym(shim, "ml_esk_state_create_gpu")) {
        fprintf(stderr, "shim entry point unavailable: %s\n", dlerror());
        result = EXIT_FAILURE;
    }
    dlclose(shim);
    if (core) dlclose(core);
    return result;
}
