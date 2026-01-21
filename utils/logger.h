//
// Created by Fazil Pasha on 6/4/25.
//

#ifndef LOGGER_H
#define LOGGER_H

// Undef the symbols if defined elsewhere
#ifdef LOG_SYSTEM_ERROR
#undef LOG_SYSTEM_ERROR
#endif

#ifdef LOG_INFO
#undef LOG_INFO
#endif

#ifdef LOG_WARN
#undef LOG_WARN
#endif

#ifdef LOG_ERROR
#undef LOG_ERROR
#endif

#ifdef LOG_DEBUG
#undef LOG_DEBUG
#endif

// ============================================================================
// Log Level Configuration
// ============================================================================

// Master switch - disables ALL logging if set to 0
#ifndef ENABLE_LOGS
#define ENABLE_LOGS 1
#endif

// Log severity levels (lower number = higher severity)
// MUST be #define for preprocessor comparison, not enum
#define LOG_LEVEL_ERROR 0
#define LOG_LEVEL_WARN  1
#define LOG_LEVEL_INFO  2
#define LOG_LEVEL_DEBUG 3

// Global log level (default for all modules)
// Set this in CMakeLists-old.txt: add_definitions(-DGLOBAL_LOG_LEVEL=LOG_LEVEL_INFO)
#ifndef GLOBAL_LOG_LEVEL
#define GLOBAL_LOG_LEVEL LOG_LEVEL_INFO  // Default: ERROR + WARN + INFO
#endif

// Module-specific level (optional override)
// Define MODULE_LOG_LEVEL before including logger.h to override global
// Or set in CMakeLists-old.txt: target_compile_definitions(MyModule PRIVATE MODULE_LOG_LEVEL=LOG_LEVEL_DEBUG)
#ifdef MODULE_LOG_LEVEL
    #define EFFECTIVE_LOG_LEVEL MODULE_LOG_LEVEL
#else
    #define EFFECTIVE_LOG_LEVEL GLOBAL_LOG_LEVEL
#endif

// Module name for log prefixing (optional)
#ifndef MODULE_NAME
#define MODULE_NAME ""
#endif

// Helper macro to add module prefix if defined
#define MODULE_PREFIX (MODULE_NAME[0] != '\0' ? "[" MODULE_NAME "] " : "")

// ============================================================================
// Log Macro Implementations
// ============================================================================

#if ENABLE_LOGS == 1
    #include <cstring>  // For std::strerror
    #include <cerrno>   // For errno
    #include <sstream>  // For std::ostringstream
    #include <unistd.h> // For write()

    /**
     * @brief Logs a system error with errno message to STDERR
     * Always enabled (critical errors)
     */
    #define LOG_SYSTEM_ERROR(msg_stream) \
        do { \
            std::ostringstream oss_err; \
            oss_err << __FILE__ << ":" << __LINE__ << " [SYSTEM_ERROR] " \
                    << MODULE_PREFIX << __func__ << ": " \
                    << msg_stream << " perror: " << std::strerror(errno) << std::endl; \
            write(STDERR_FILENO, oss_err.str().c_str(), oss_err.str().length()); \
        } while (0)

    // ERROR: Always enabled (severity 0)
    #if EFFECTIVE_LOG_LEVEL >= LOG_LEVEL_ERROR
        /**
         * @brief Logs an application error to STDERR
         * Enabled when: EFFECTIVE_LOG_LEVEL >= ERROR (always)
         */
        #define LOG_ERROR(msg_stream) \
            do { \
                std::ostringstream oss_err; \
                oss_err << __FILE__ << ":" << __LINE__ << " [ERROR] " \
                        << MODULE_PREFIX << __func__ << ": " \
                        << msg_stream << std::endl; \
                write(STDERR_FILENO, oss_err.str().c_str(), oss_err.str().length()); \
            } while (0)
    #else
        #define LOG_ERROR(msg_stream) do {} while (0)
    #endif

    // WARN: Enabled when level >= WARN (1)
    #if EFFECTIVE_LOG_LEVEL >= LOG_LEVEL_WARN
        /**
         * @brief Logs a warning message to STDOUT
         * Enabled when: EFFECTIVE_LOG_LEVEL >= WARN
         */
        #define LOG_WARN(msg_stream) \
            do { \
                std::ostringstream oss_warn; \
                oss_warn << __FILE__ << ":" << __LINE__ << " [WARN] " \
                         << MODULE_PREFIX << __func__ << ": " \
                         << msg_stream << std::endl; \
                write(STDOUT_FILENO, oss_warn.str().c_str(), oss_warn.str().length()); \
            } while (0)
    #else
        #define LOG_WARN(msg_stream) do {} while (0)
    #endif

    // INFO: Enabled when level >= INFO (2)
    #if EFFECTIVE_LOG_LEVEL >= LOG_LEVEL_INFO
        /**
         * @brief Logs an informational message to STDOUT
         * Enabled when: EFFECTIVE_LOG_LEVEL >= INFO
         */
        #define LOG_INFO(msg_stream) \
            do { \
                std::ostringstream oss_info; \
                oss_info << __FILE__ << ":" << __LINE__ << " [INFO] " \
                         << MODULE_PREFIX << __func__ << ": " \
                         << msg_stream << std::endl; \
                write(STDOUT_FILENO, oss_info.str().c_str(), oss_info.str().length()); \
            } while (0)
    #else
        #define LOG_INFO(msg_stream) do {} while (0)
    #endif

    // DEBUG: Enabled when level >= DEBUG (3)
    #if EFFECTIVE_LOG_LEVEL >= LOG_LEVEL_DEBUG
        /**
         * @brief Logs a debug message to STDOUT
         * Enabled when: EFFECTIVE_LOG_LEVEL >= DEBUG
         */
        #define LOG_DEBUG(msg_stream) \
            do { \
                std::ostringstream oss_debug; \
                oss_debug << __FILE__ << ":" << __LINE__ << " [DEBUG] " \
                          << MODULE_PREFIX << __func__ << ": " \
                          << msg_stream << std::endl; \
                write(STDOUT_FILENO, oss_debug.str().c_str(), oss_debug.str().length()); \
            } while (0)
    #else
        #define LOG_DEBUG(msg_stream) do {} while (0)
    #endif

#else // ENABLE_LOGS == 0 (all logging disabled)

    #define LOG_SYSTEM_ERROR(msg_stream) do {} while (0)
    #define LOG_ERROR(msg_stream)        do {} while (0)
    #define LOG_WARN(msg_stream)         do {} while (0)
    #define LOG_INFO(msg_stream)         do {} while (0)
    #define LOG_DEBUG(msg_stream)        do {} while (0)

#endif // ENABLE_LOGS

#endif //LOGGER_H
