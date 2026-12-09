import { Cause, Effect, Exit, Schema, Stream } from "effect"
import { HttpClientRequest, HttpClientResponse } from "effect/http"
import { withLanguage, type Custom } from "./api.js"
import { fromWebRequest } from "./fetch-middleware.js"
import { flattenRequest, wrapSystemUpdate } from "./protocols/shared.js"
import { providerErrorMessage } from "./provider-error.js"
import { RequestExecutor } from "./route/executor.js"
import { networkError, responseStream } from "./route/executor-service.js"
import { AIError, UserMessage, type LLMRequest, type StreamEvent, type TextPart } from "./schema/index.js"
import { encodeJson } from "./utils/json.js"
import { isRecord } from "./utils/record.js"

/** `fetch`'s own signature. */
export type Fetch = (input: string | URL | Request, init?: RequestInit) => Promise<Response>

/** What `stream` is given besides the request. */
export interface Context {
  /**
   * Sends one request like `fetch`, and like `fetch` returns every response, failed statuses included. The request's
   * TLS, timeouts and `fetch` apply, and so do the caller's and the client's middleware. Hand it to the SDK the API
   * wraps.
   */
  readonly fetch: Fetch
  /** Aborts when the call is interrupted or its events are no longer read. */
  readonly signal: AbortSignal
  readonly apiKey?: LLMRequest["apiKey"]
}

/**
 * Turns a normalized request into events; the last one must be a `finish` event. It may fail with anything: an
 * `AIError` fails the call as is; a failed response or a network failure `fetch` saw, a failed `Response` it fails
 * with, or a runtime network error (such as one with code `ECONNRESET`) is classified like a built-in API's; and
 * anything else by its message and body.
 */
export type StreamFunction = (request: LLMRequest, context: Context) => Stream.Stream<StreamEvent, unknown>

/**
 * A language API from one function, served by a provider like a built-in one (`with` included). The request it gets
 * is normalized: tool namespaces flattened (definitions, past calls and results, a forced choice), chronological
 * system messages sent as `<system-update>` user text in place, tool updates folded into `request.tools`, and tool
 * schemas passed through unsanitized.
 */
export const make = <const Name extends string>(input: {
  readonly name: Name
  readonly kind: "language"
  readonly stream: StreamFunction
  /** Sends this API's requests instead of the client's HTTP executor, unless a request names its own `http.fetch`. */
  readonly fetch?: typeof globalThis.fetch
}): Custom<Name> => ({
  name: input.name,
  kind: input.kind,
  compact: undefined,
  run: (request, { runtime, options }) =>
    Stream.unwrap(
      Effect.gen(function* () {
        const services = yield* Effect.context<never>()
        const controller = yield* Effect.acquireRelease(
          Effect.sync(() => new AbortController()),
          (controller) => Effect.sync(() => controller.abort()),
        )
        const execute = RequestExecutor.withTimeout(
          RequestExecutor.withTls(runtime.http.execute, request.http?.tls),
          request.http?.timeout,
        )
        const send = RequestExecutor.withFetch(request.http?.fetch ?? input.fetch, options?.http)
        // The last failed response and network failure this call's `fetch` saw; they explain what the function fails with.
        const seen: { response?: AIError; transport?: AIError } = {}
        const toWeb = (response: HttpClientResponse.HttpClientResponse) =>
          new Response(
            NULL_BODY.has(response.status)
              ? null
              : Stream.toReadableStreamWith(
                  responseStream(response).pipe(
                    Stream.tapError((error) => Effect.sync(() => (seen.transport = error))),
                  ),
                  services,
                ),
            { status: response.status, headers: response.headers },
          )
        const fetch: Fetch = async (url, init) => {
          const web = url instanceof Request ? new Request(url, init) : new Request(String(url), init)
          const exit = await Effect.runPromiseExitWith(services)(
            Effect.promise(() => fromWebRequest(web, undefined)).pipe(
              Effect.flatMap((sent) => execute(sent, send)),
              Effect.map(toWeb),
              // The executor reads and classifies a failed response; the function gets it back as `fetch` would.
              Effect.catch((error) => {
                const reason = error.reason
                if (reason._tag === "Transport" || !("http" in reason) || reason.http === undefined) {
                  seen.transport = error
                  return Effect.fail(error)
                }
                seen.response = error
                return Effect.succeed(
                  new Response(reason.body ?? null, { status: reason.http.status, headers: reason.http.headers }),
                )
              }),
            ),
            { signal: AbortSignal.any([controller.signal, web.signal]) },
          )
          if (Exit.isFailure(exit)) throw Cause.squash(exit.cause)
          return exit.value
        }
        // Whether the function has emitted an event, which makes a network failure one reading the response.
        const reading = { started: false }
        return input.stream(normalize(request), { fetch, signal: controller.signal, apiKey: request.apiKey }).pipe(
          Stream.tap(() => Effect.sync(() => (reading.started = true))),
          Stream.catch((error) => {
            if (error instanceof AIError) return Stream.fail(error)
            const known = seen.response ?? seen.transport
            if (known) return Stream.fail(known)
            if (error instanceof Response && error.status >= 400)
              return Stream.fromEffect(
                RequestExecutor.failedResponse(HttpClientResponse.fromWeb(HttpClientRequest.post(error.url), error)),
              ).pipe(Stream.flatMap(Stream.fail))
            return Stream.fail(networkError(error, reading.started ? "read" : "request") ?? thrownError(error))
          }),
        )
      }),
    ),
  with: withLanguage as Custom<Name>["with"],
})

// A null-body status can't be given a body, even an empty one.
const NULL_BODY = new Set([204, 205, 304])

const normalize = (request: LLMRequest): LLMRequest => {
  const flat = flattenRequest(request)
  return {
    ...flat,
    messages: flat.messages.map((message) => {
      if (message.role !== "system" || message.content.length === 0) return message
      const text = message.content.filter((part): part is TextPart => part.type === "text")
      return new UserMessage({
        id: message.id,
        role: "user",
        content: [{ type: "text", text: wrapSystemUpdate(text), cache: text.at(-1)?.cache }],
      })
    }),
  }
}

// A failure no response or network failure explains. An object's `value`, such as the payload a validation error
// rejected, can carry the provider's error and its codes.
const thrownError = (error: unknown) => {
  const value = isRecord(error) ? error.value : undefined
  return RequestExecutor.httpFailure({
    message: thrownMessage(error, value),
    data: value ?? error,
    responseBody:
      typeof error === "string"
        ? error
        : error instanceof Error || !Schema.is(Schema.Json)(error)
          ? undefined
          : encodeJson(error),
    cause: error,
  })
}

const thrownMessage = (error: unknown, value: unknown) => {
  const message =
    error instanceof Error
      ? error.message
      : typeof error === "string"
        ? error
        : [error, value]
            .map((item) =>
              typeof item === "string"
                ? providerErrorMessage(item)
                : isRecord(item) && Schema.is(Schema.Json)(item)
                  ? providerErrorMessage(encodeJson(item))
                  : undefined,
            )
            .find((item) => item !== undefined)
  return message === undefined || message.trim() === "" ? "Provider request failed" : message
}

export * as CustomApi from "./custom-api.js"
